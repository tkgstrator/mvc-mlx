// MVCVirtualMic.c — Native macOS CoreAudio HAL AudioServerPlugIn for MVC-MLX.
// Exposes "MVC-MLX Audio" (48 kHz, 2ch Float32 virtual loopback device) so OBS,
// Discord, Zoom, etc. can receive real-time converted voice directly from MVCStudio
// without installing third-party virtual audio drivers.

#include <CoreAudio/AudioServerPlugIn.h>
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

// MARK: - Constants

#define kPlugIn_BundleID            "com.mvcmlx.virtualmic.driver"
#define kDevice_Name                "MVC-MLX Virtual Mic"
#define kDevice_Manufacturer        "MVC-MLX"
#define kDevice_UID                 "com.mvcmlx.virtualmic.device"
#define kDevice_ModelUID            "com.mvcmlx.virtualmic.model"

enum {
    kObjectID_PlugIn        = kAudioObjectPlugInObject, // 1
    kObjectID_Device        = 2,
    kObjectID_Stream_Input  = 3,
    kObjectID_Stream_Output = 4,
};

#define kSampleRate                 48000.0
#define kNumChannels                2
#define kBytesPerChannel            4
#define kBytesPerFrame              (kNumChannels * kBytesPerChannel)
#define kRingBufferFrames           16384u // power of 2 (~341.3 ms @ 48 kHz)
#define kRingBufferMask             (kRingBufferFrames - 1u)
#define kClockPeriodFrames          16384u
#define kSafetyOffsetFrames         128u

// MARK: - Global Driver State

static pthread_mutex_t              gStateMutex = PTHREAD_MUTEX_INITIALIZER;
static AudioServerPlugInHostRef     gHost = NULL;
static UInt32                       gRefCount = 0;
static UInt32                       gIOClientCount = 0;
static UInt32                       gClockSeed = 1;
static Float64                      gHostTicksPerFrame = 0.0;
static UInt64                       gAnchorHostTime = 0;

// Lock-free sample-time-indexed stereo Float32 loopback ring buffer
static float                        gRingBuffer[kRingBufferFrames * kNumChannels];
static _Atomic uint64_t             gLastWriteEndSample = 0;

// MARK: - Forward Declarations

static HRESULT  MVC_QueryInterface(void* inDriver, REFIID inUUID, LPVOID* outInterface);
static ULONG    MVC_AddRef(void* inDriver);
static ULONG    MVC_Release(void* inDriver);
static OSStatus MVC_Initialize(AudioServerPlugInDriverRef inDriver, AudioServerPlugInHostRef inHost);
static OSStatus MVC_CreateDevice(AudioServerPlugInDriverRef inDriver, CFDictionaryRef inDescription, const AudioServerPlugInClientInfo* inClientInfo, AudioObjectID* outDeviceObjectID);
static OSStatus MVC_DestroyDevice(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID);
static OSStatus MVC_AddDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo);
static OSStatus MVC_RemoveDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo);
static OSStatus MVC_PerformDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo);
static OSStatus MVC_AbortDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo);
static Boolean  MVC_HasProperty(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress);
static OSStatus MVC_IsPropertySettable(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, Boolean* outIsSettable);
static OSStatus MVC_GetPropertyDataSize(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32* outDataSize);
static OSStatus MVC_GetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, UInt32* outDataSize, void* outData);
static OSStatus MVC_SetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, const void* inData);
static OSStatus MVC_StartIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID);
static OSStatus MVC_StopIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID);
static OSStatus MVC_GetZeroTimeStamp(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, Float64* outSampleTime, UInt64* outHostTime, UInt64* outSeed);
static OSStatus MVC_WillDoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, Boolean* outWillDo, Boolean* outWillDoInPlace);
static OSStatus MVC_BeginIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo);
static OSStatus MVC_DoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, AudioObjectID inStreamObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo, void* ioMainBuffer, void* ioSecondaryBuffer);
static OSStatus MVC_EndIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo);

static AudioServerPlugInDriverInterface gDriverInterface = {
    NULL,
    MVC_QueryInterface,
    MVC_AddRef,
    MVC_Release,
    MVC_Initialize,
    MVC_CreateDevice,
    MVC_DestroyDevice,
    MVC_AddDeviceClient,
    MVC_RemoveDeviceClient,
    MVC_PerformDeviceConfigurationChange,
    MVC_AbortDeviceConfigurationChange,
    MVC_HasProperty,
    MVC_IsPropertySettable,
    MVC_GetPropertyDataSize,
    MVC_GetPropertyData,
    MVC_SetPropertyData,
    MVC_StartIO,
    MVC_StopIO,
    MVC_GetZeroTimeStamp,
    MVC_WillDoIOOperation,
    MVC_BeginIOOperation,
    MVC_DoIOOperation,
    MVC_EndIOOperation,
};

static AudioServerPlugInDriverInterface* gDriverInterfacePtr = &gDriverInterface;
static AudioServerPlugInDriverRef        gDriverRef = &gDriverInterfacePtr;

// MARK: - Helpers

static AudioStreamBasicDescription MakeStreamFormat(void) {
    AudioStreamBasicDescription fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.mSampleRate       = kSampleRate;
    fmt.mFormatID         = kAudioFormatLinearPCM;
    fmt.mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagsNativeEndian | kAudioFormatFlagIsPacked;
    fmt.mBytesPerPacket   = kBytesPerFrame;
    fmt.mFramesPerPacket  = 1;
    fmt.mBytesPerFrame    = kBytesPerFrame;
    fmt.mChannelsPerFrame = kNumChannels;
    fmt.mBitsPerChannel   = kBytesPerChannel * 8;
    return fmt;
}

static AudioStreamRangedDescription MakeStreamRangedFormat(void) {
    AudioStreamRangedDescription desc;
    desc.mFormat = MakeStreamFormat();
    desc.mSampleRateRange.mMinimum = kSampleRate;
    desc.mSampleRateRange.mMaximum = kSampleRate;
    return desc;
}

// MARK: - Factory & IUnknown

__attribute__((visibility("default")))
void* MVCVirtualMic_Create(CFAllocatorRef inAllocator, CFUUIDRef inRequestedTypeUUID) {
    (void)inAllocator;
    if (inRequestedTypeUUID == NULL) {
        return NULL;
    }
    if (CFEqual(inRequestedTypeUUID, kAudioServerPlugInTypeUUID)) {
        return gDriverRef;
    }
    return NULL;
}

static HRESULT MVC_QueryInterface(void* inDriver, REFIID inUUID, LPVOID* outInterface) {
    if (inDriver != gDriverRef || outInterface == NULL) {
        return E_POINTER;
    }
    CFUUIDRef req = CFUUIDCreateFromUUIDBytes(NULL, inUUID);
    Boolean match = CFEqual(req, IUnknownUUID) || CFEqual(req, kAudioServerPlugInDriverInterfaceUUID);
    CFRelease(req);
    if (!match) {
        *outInterface = NULL;
        return E_NOINTERFACE;
    }
    MVC_AddRef(inDriver);
    *outInterface = gDriverRef;
    return S_OK;
}

static ULONG MVC_AddRef(void* inDriver) {
    if (inDriver != gDriverRef) return 0;
    pthread_mutex_lock(&gStateMutex);
    UInt32 c = ++gRefCount;
    pthread_mutex_unlock(&gStateMutex);
    return c;
}

static ULONG MVC_Release(void* inDriver) {
    if (inDriver != gDriverRef) return 0;
    pthread_mutex_lock(&gStateMutex);
    UInt32 c = (gRefCount > 0) ? --gRefCount : 0;
    pthread_mutex_unlock(&gStateMutex);
    return c;
}

// MARK: - Lifecycle

static OSStatus MVC_Initialize(AudioServerPlugInDriverRef inDriver, AudioServerPlugInHostRef inHost) {
    if (inDriver != gDriverRef) return kAudioHardwareBadObjectError;
    pthread_mutex_lock(&gStateMutex);
    gHost = inHost;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    Float64 hostFreq = (Float64)tb.denom / (Float64)tb.numer * 1000000000.0;
    gHostTicksPerFrame = hostFreq / kSampleRate;
    memset(gRingBuffer, 0, sizeof(gRingBuffer));
    atomic_store_explicit(&gLastWriteEndSample, 0, memory_order_relaxed);
    pthread_mutex_unlock(&gStateMutex);
    return kAudioHardwareNoError;
}

static OSStatus MVC_CreateDevice(AudioServerPlugInDriverRef inDriver, CFDictionaryRef inDescription, const AudioServerPlugInClientInfo* inClientInfo, AudioObjectID* outDeviceObjectID) {
    (void)inDriver; (void)inDescription; (void)inClientInfo; (void)outDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus MVC_DestroyDevice(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID) {
    (void)inDriver; (void)inDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus MVC_AddDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientInfo;
    return kAudioHardwareNoError;
}

static OSStatus MVC_RemoveDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientInfo;
    return kAudioHardwareNoError;
}

static OSStatus MVC_PerformDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inChangeAction; (void)inChangeInfo;
    return kAudioHardwareNoError;
}

static OSStatus MVC_AbortDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inChangeAction; (void)inChangeInfo;
    return kAudioHardwareNoError;
}

// MARK: - PlugIn Object Properties

static Boolean HasPlugInProperty(const AudioObjectPropertyAddress* addr) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyManufacturer:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList:
        case kAudioPlugInPropertyTranslateUIDToDevice:
        case kAudioPlugInPropertyResourceBundle:
            return true;
        default:
            return false;
    }
}

static OSStatus GetPlugInPropertySize(const AudioObjectPropertyAddress* addr, UInt32* outSize) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outSize = sizeof(AudioClassID); return noErr;
        case kAudioObjectPropertyOwner:
            *outSize = sizeof(AudioObjectID); return noErr;
        case kAudioObjectPropertyManufacturer:
        case kAudioPlugInPropertyResourceBundle:
            *outSize = sizeof(CFStringRef); return noErr;
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList:
            *outSize = sizeof(AudioObjectID); return noErr;
        case kAudioPlugInPropertyTranslateUIDToDevice:
            *outSize = sizeof(AudioObjectID); return noErr;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus GetPlugInPropertyData(const AudioObjectPropertyAddress* addr, UInt32 qSize, const void* qData, UInt32 inSize, UInt32* outSize, void* outData) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
            if (inSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID*)outData = kAudioObjectClassID;
            *outSize = sizeof(AudioClassID);
            return noErr;
        case kAudioObjectPropertyClass:
            if (inSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID*)outData = kAudioPlugInClassID;
            *outSize = sizeof(AudioClassID);
            return noErr;
        case kAudioObjectPropertyOwner:
            if (inSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            *(AudioObjectID*)outData = kAudioObjectUnknown;
            *outSize = sizeof(AudioObjectID);
            return noErr;
        case kAudioObjectPropertyManufacturer:
            if (inSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef*)outData = CFSTR(kDevice_Manufacturer);
            *outSize = sizeof(CFStringRef);
            return noErr;
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList: {
            UInt32 count = (inSize >= sizeof(AudioObjectID)) ? 1 : 0;
            if (count == 1) *(AudioObjectID*)outData = kObjectID_Device;
            *outSize = count * sizeof(AudioObjectID);
            return noErr;
        }
        case kAudioPlugInPropertyTranslateUIDToDevice: {
            if (inSize < sizeof(AudioObjectID) || qSize < sizeof(CFStringRef) || qData == NULL) {
                return kAudioHardwareBadPropertySizeError;
            }
            CFStringRef uid = *(const CFStringRef*)qData;
            *(AudioObjectID*)outData = (uid && CFEqual(uid, CFSTR(kDevice_UID))) ? kObjectID_Device : kAudioObjectUnknown;
            *outSize = sizeof(AudioObjectID);
            return noErr;
        }
        case kAudioPlugInPropertyResourceBundle:
            if (inSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef*)outData = CFSTR("");
            *outSize = sizeof(CFStringRef);
            return noErr;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

// MARK: - Device Object Properties

static Boolean HasDeviceProperty(const AudioObjectPropertyAddress* addr) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyDeviceUID:
        case kAudioDevicePropertyModelUID:
        case kAudioDevicePropertyTransportType:
        case kAudioDevicePropertyRelatedDevices:
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertyStreams:
        case kAudioObjectPropertyControlList:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyNominalSampleRate:
        case kAudioDevicePropertyAvailableNominalSampleRates:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyPreferredChannelsForStereo:
        case kAudioDevicePropertyPreferredChannelLayout:
        case kAudioDevicePropertyZeroTimeStampPeriod:
            return true;
        default:
            return false;
    }
}

static OSStatus GetDevicePropertySize(const AudioObjectPropertyAddress* addr, UInt32* outSize) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outSize = sizeof(AudioClassID); return noErr;
        case kAudioObjectPropertyOwner:
        case kAudioDevicePropertyRelatedDevices:
            *outSize = sizeof(AudioObjectID); return noErr;
        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer:
        case kAudioDevicePropertyDeviceUID:
        case kAudioDevicePropertyModelUID:
            *outSize = sizeof(CFStringRef); return noErr;
        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyStreams:
            if (addr->mScope == kAudioObjectPropertyScopeInput || addr->mScope == kAudioObjectPropertyScopeOutput) {
                *outSize = sizeof(AudioObjectID);
            } else {
                *outSize = 2 * sizeof(AudioObjectID);
            }
            return noErr;
        case kAudioObjectPropertyControlList:
            *outSize = 0; return noErr;
        case kAudioDevicePropertyTransportType:
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyZeroTimeStampPeriod:
            *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyNominalSampleRate:
            *outSize = sizeof(Float64); return noErr;
        case kAudioDevicePropertyAvailableNominalSampleRates:
            *outSize = sizeof(AudioValueRange); return noErr;
        case kAudioDevicePropertyPreferredChannelsForStereo:
            *outSize = 2 * sizeof(UInt32); return noErr;
        case kAudioDevicePropertyPreferredChannelLayout:
            *outSize = (UInt32)(offsetof(AudioChannelLayout, mChannelDescriptions) + kNumChannels * sizeof(AudioChannelDescription));
            return noErr;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus GetDevicePropertyData(const AudioObjectPropertyAddress* addr, UInt32 inSize, UInt32* outSize, void* outData) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
            if (inSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID*)outData = kAudioObjectClassID; *outSize = sizeof(AudioClassID); return noErr;
        case kAudioObjectPropertyClass:
            if (inSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID*)outData = kAudioDeviceClassID; *outSize = sizeof(AudioClassID); return noErr;
        case kAudioObjectPropertyOwner:
            if (inSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            *(AudioObjectID*)outData = kObjectID_PlugIn; *outSize = sizeof(AudioObjectID); return noErr;
        case kAudioObjectPropertyName:
            if (inSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef*)outData = CFSTR(kDevice_Name); *outSize = sizeof(CFStringRef); return noErr;
        case kAudioObjectPropertyManufacturer:
            if (inSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef*)outData = CFSTR(kDevice_Manufacturer); *outSize = sizeof(CFStringRef); return noErr;
        case kAudioDevicePropertyDeviceUID:
            if (inSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef*)outData = CFSTR(kDevice_UID); *outSize = sizeof(CFStringRef); return noErr;
        case kAudioDevicePropertyModelUID:
            if (inSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef*)outData = CFSTR(kDevice_ModelUID); *outSize = sizeof(CFStringRef); return noErr;
        case kAudioDevicePropertyTransportType:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = kAudioDeviceTransportTypeVirtual; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyRelatedDevices:
            if (inSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            *(AudioObjectID*)outData = kObjectID_Device; *outSize = sizeof(AudioObjectID); return noErr;
        case kAudioDevicePropertyClockDomain:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 0; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyDeviceIsAlive:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 1; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyDeviceIsRunning:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            pthread_mutex_lock(&gStateMutex);
            *(UInt32*)outData = (gIOClientCount > 0) ? 1 : 0;
            pthread_mutex_unlock(&gStateMutex);
            *outSize = sizeof(UInt32);
            return noErr;
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 1; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 0; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyLatency:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 0; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertySafetyOffset:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = kSafetyOffsetFrames; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyIsHidden:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 0; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyZeroTimeStampPeriod:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = kClockPeriodFrames; *outSize = sizeof(UInt32); return noErr;
        case kAudioDevicePropertyNominalSampleRate:
            if (inSize < sizeof(Float64)) return kAudioHardwareBadPropertySizeError;
            *(Float64*)outData = kSampleRate; *outSize = sizeof(Float64); return noErr;
        case kAudioDevicePropertyAvailableNominalSampleRates: {
            if (inSize < sizeof(AudioValueRange)) return kAudioHardwareBadPropertySizeError;
            AudioValueRange* r = (AudioValueRange*)outData;
            r->mMinimum = kSampleRate;
            r->mMaximum = kSampleRate;
            *outSize = sizeof(AudioValueRange);
            return noErr;
        }
        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyStreams: {
            AudioObjectID* list = (AudioObjectID*)outData;
            UInt32 maxItems = inSize / sizeof(AudioObjectID);
            if (addr->mScope == kAudioObjectPropertyScopeInput) {
                UInt32 n = (maxItems >= 1) ? 1 : 0;
                if (n) list[0] = kObjectID_Stream_Input;
                *outSize = n * sizeof(AudioObjectID);
            } else if (addr->mScope == kAudioObjectPropertyScopeOutput) {
                UInt32 n = (maxItems >= 1) ? 1 : 0;
                if (n) list[0] = kObjectID_Stream_Output;
                *outSize = n * sizeof(AudioObjectID);
            } else {
                UInt32 n = (maxItems >= 2) ? 2 : maxItems;
                if (n >= 1) list[0] = kObjectID_Stream_Input;
                if (n >= 2) list[1] = kObjectID_Stream_Output;
                *outSize = n * sizeof(AudioObjectID);
            }
            return noErr;
        }
        case kAudioObjectPropertyControlList:
            *outSize = 0; return noErr;
        case kAudioDevicePropertyPreferredChannelsForStereo: {
            if (inSize < 2 * sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            UInt32* ch = (UInt32*)outData;
            ch[0] = 1; ch[1] = 2;
            *outSize = 2 * sizeof(UInt32);
            return noErr;
        }
        case kAudioDevicePropertyPreferredChannelLayout: {
            UInt32 need = (UInt32)(offsetof(AudioChannelLayout, mChannelDescriptions) + kNumChannels * sizeof(AudioChannelDescription));
            if (inSize < need) return kAudioHardwareBadPropertySizeError;
            AudioChannelLayout* layout = (AudioChannelLayout*)outData;
            memset(layout, 0, need);
            layout->mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions;
            layout->mNumberChannelDescriptions = kNumChannels;
            layout->mChannelDescriptions[0].mChannelLabel = kAudioChannelLabel_Left;
            layout->mChannelDescriptions[1].mChannelLabel = kAudioChannelLabel_Right;
            *outSize = need;
            return noErr;
        }
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

// MARK: - Stream Object Properties

static Boolean HasStreamProperty(const AudioObjectPropertyAddress* addr) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency:
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            return true;
        default:
            return false;
    }
}

static OSStatus GetStreamPropertySize(const AudioObjectPropertyAddress* addr, UInt32* outSize) {
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outSize = sizeof(AudioClassID); return noErr;
        case kAudioObjectPropertyOwner:
            *outSize = sizeof(AudioObjectID); return noErr;
        case kAudioObjectPropertyOwnedObjects:
            *outSize = 0; return noErr;
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency:
            *outSize = sizeof(UInt32); return noErr;
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
            *outSize = sizeof(AudioStreamBasicDescription); return noErr;
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            *outSize = sizeof(AudioStreamRangedDescription); return noErr;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus GetStreamPropertyData(AudioObjectID objID, const AudioObjectPropertyAddress* addr, UInt32 inSize, UInt32* outSize, void* outData) {
    Boolean isInput = (objID == kObjectID_Stream_Input);
    switch (addr->mSelector) {
        case kAudioObjectPropertyBaseClass:
            if (inSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID*)outData = kAudioObjectClassID; *outSize = sizeof(AudioClassID); return noErr;
        case kAudioObjectPropertyClass:
            if (inSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID*)outData = kAudioStreamClassID; *outSize = sizeof(AudioClassID); return noErr;
        case kAudioObjectPropertyOwner:
            if (inSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            *(AudioObjectID*)outData = kObjectID_Device; *outSize = sizeof(AudioObjectID); return noErr;
        case kAudioObjectPropertyOwnedObjects:
            *outSize = 0; return noErr;
        case kAudioStreamPropertyIsActive:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 1; *outSize = sizeof(UInt32); return noErr;
        case kAudioStreamPropertyDirection:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = isInput ? 1 : 0; // 1 = input, 0 = output
            *outSize = sizeof(UInt32); return noErr;
        case kAudioStreamPropertyTerminalType:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = isInput ? kAudioStreamTerminalTypeMicrophone : kAudioStreamTerminalTypeSpeaker;
            *outSize = sizeof(UInt32); return noErr;
        case kAudioStreamPropertyStartingChannel:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 1; *outSize = sizeof(UInt32); return noErr;
        case kAudioStreamPropertyLatency:
            if (inSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32*)outData = 0; *outSize = sizeof(UInt32); return noErr;
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
            if (inSize < sizeof(AudioStreamBasicDescription)) return kAudioHardwareBadPropertySizeError;
            *(AudioStreamBasicDescription*)outData = MakeStreamFormat();
            *outSize = sizeof(AudioStreamBasicDescription); return noErr;
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            if (inSize < sizeof(AudioStreamRangedDescription)) return kAudioHardwareBadPropertySizeError;
            *(AudioStreamRangedDescription*)outData = MakeStreamRangedFormat();
            *outSize = sizeof(AudioStreamRangedDescription); return noErr;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

// MARK: - Property Dispatch

static Boolean MVC_HasProperty(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress) {
    (void)inClientProcessID;
    if (inDriver != gDriverRef || inAddress == NULL) return false;
    switch (inObjectID) {
        case kObjectID_PlugIn:        return HasPlugInProperty(inAddress);
        case kObjectID_Device:        return HasDeviceProperty(inAddress);
        case kObjectID_Stream_Input:
        case kObjectID_Stream_Output: return HasStreamProperty(inAddress);
        default:                      return false;
    }
}

static OSStatus MVC_IsPropertySettable(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, Boolean* outIsSettable) {
    (void)inClientProcessID;
    if (inDriver != gDriverRef || inAddress == NULL || outIsSettable == NULL) return kAudioHardwareBadObjectError;
    if (!MVC_HasProperty(inDriver, inObjectID, inClientProcessID, inAddress)) return kAudioHardwareUnknownPropertyError;
    *outIsSettable = false;
    return noErr;
}

static OSStatus MVC_GetPropertyDataSize(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32* outDataSize) {
    (void)inClientProcessID; (void)inQualifierDataSize; (void)inQualifierData;
    if (inDriver != gDriverRef || inAddress == NULL || outDataSize == NULL) return kAudioHardwareBadObjectError;
    switch (inObjectID) {
        case kObjectID_PlugIn:        return GetPlugInPropertySize(inAddress, outDataSize);
        case kObjectID_Device:        return GetDevicePropertySize(inAddress, outDataSize);
        case kObjectID_Stream_Input:
        case kObjectID_Stream_Output: return GetStreamPropertySize(inAddress, outDataSize);
        default:                      return kAudioHardwareBadObjectError;
    }
}

static OSStatus MVC_GetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, UInt32* outDataSize, void* outData) {
    (void)inClientProcessID;
    if (inDriver != gDriverRef || inAddress == NULL || outDataSize == NULL || outData == NULL) return kAudioHardwareBadObjectError;
    switch (inObjectID) {
        case kObjectID_PlugIn:        return GetPlugInPropertyData(inAddress, inQualifierDataSize, inQualifierData, inDataSize, outDataSize, outData);
        case kObjectID_Device:        return GetDevicePropertyData(inAddress, inDataSize, outDataSize, outData);
        case kObjectID_Stream_Input:
        case kObjectID_Stream_Output: return GetStreamPropertyData(inObjectID, inAddress, inDataSize, outDataSize, outData);
        default:                      return kAudioHardwareBadObjectError;
    }
}

static OSStatus MVC_SetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, const void* inData) {
    (void)inDriver; (void)inObjectID; (void)inClientProcessID; (void)inAddress;
    (void)inQualifierDataSize; (void)inQualifierData; (void)inDataSize; (void)inData;
    return kAudioHardwareUnsupportedOperationError;
}

// MARK: - Real-Time IO & Loopback Ring Buffer

static OSStatus MVC_StartIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID) {
    (void)inClientID;
    if (inDriver != gDriverRef || inDeviceObjectID != kObjectID_Device) return kAudioHardwareBadObjectError;
    pthread_mutex_lock(&gStateMutex);
    if (gIOClientCount == 0) {
        gAnchorHostTime = mach_absolute_time();
        gClockSeed++;
        memset(gRingBuffer, 0, sizeof(gRingBuffer));
        atomic_store_explicit(&gLastWriteEndSample, 0, memory_order_release);
    }
    gIOClientCount++;
    pthread_mutex_unlock(&gStateMutex);
    return noErr;
}

static OSStatus MVC_StopIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID) {
    (void)inClientID;
    if (inDriver != gDriverRef || inDeviceObjectID != kObjectID_Device) return kAudioHardwareBadObjectError;
    pthread_mutex_lock(&gStateMutex);
    if (gIOClientCount > 0) {
        gIOClientCount--;
    }
    if (gIOClientCount == 0) {
        memset(gRingBuffer, 0, sizeof(gRingBuffer));
        atomic_store_explicit(&gLastWriteEndSample, 0, memory_order_release);
    }
    pthread_mutex_unlock(&gStateMutex);
    return noErr;
}

static OSStatus MVC_GetZeroTimeStamp(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, Float64* outSampleTime, UInt64* outHostTime, UInt64* outSeed) {
    (void)inClientID;
    if (inDriver != gDriverRef || inDeviceObjectID != kObjectID_Device) return kAudioHardwareBadObjectError;
    UInt64 now = mach_absolute_time();
    Float64 ticksPerPeriod = gHostTicksPerFrame * (Float64)kClockPeriodFrames;
    UInt64 elapsedTicks = (now >= gAnchorHostTime) ? (now - gAnchorHostTime) : 0;
    UInt64 periods = (ticksPerPeriod > 0.0) ? (UInt64)((Float64)elapsedTicks / ticksPerPeriod) : 0;
    *outSampleTime = (Float64)(periods * (UInt64)kClockPeriodFrames);
    *outHostTime   = gAnchorHostTime + (UInt64)((Float64)periods * ticksPerPeriod);
    *outSeed       = gClockSeed;
    return noErr;
}

static OSStatus MVC_WillDoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, Boolean* outWillDo, Boolean* outWillDoInPlace) {
    (void)inClientID;
    if (inDriver != gDriverRef || inDeviceObjectID != kObjectID_Device || !outWillDo || !outWillDoInPlace) {
        return kAudioHardwareBadObjectError;
    }
    switch (inOperationID) {
        case kAudioServerPlugInIOOperationReadInput:
        case kAudioServerPlugInIOOperationWriteMix:
            *outWillDo = true;
            *outWillDoInPlace = true;
            return noErr;
        default:
            *outWillDo = false;
            *outWillDoInPlace = true;
            return noErr;
    }
}

static OSStatus MVC_BeginIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID; (void)inOperationID; (void)inIOBufferFrameSize; (void)inIOCycleInfo;
    return noErr;
}

static OSStatus MVC_DoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, AudioObjectID inStreamObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo, void* ioMainBuffer, void* ioSecondaryBuffer) {
    (void)inStreamObjectID; (void)inClientID; (void)ioSecondaryBuffer;
    if (inDriver != gDriverRef || inDeviceObjectID != kObjectID_Device || !ioMainBuffer || !inIOCycleInfo) {
        return kAudioHardwareBadObjectError;
    }

    float* buf = (float*)ioMainBuffer;
    const uint32_t nFrames = inIOBufferFrameSize;

    if (inOperationID == kAudioServerPlugInIOOperationWriteMix) {
        uint64_t t0 = (inIOCycleInfo->mOutputTime.mSampleTime >= 0.0)
            ? (uint64_t)inIOCycleInfo->mOutputTime.mSampleTime
            : 0ULL;
        uint32_t startIdx = (uint32_t)(t0 & kRingBufferMask);
        uint32_t firstFrames = kRingBufferFrames - startIdx;
        if (firstFrames > nFrames) firstFrames = nFrames;
        memcpy(&gRingBuffer[startIdx * kNumChannels], buf, (size_t)firstFrames * kBytesPerFrame);
        if (nFrames > firstFrames) {
            uint32_t rem = nFrames - firstFrames;
            memcpy(&gRingBuffer[0], &buf[firstFrames * kNumChannels], (size_t)rem * kBytesPerFrame);
        }
        atomic_store_explicit(&gLastWriteEndSample, t0 + (uint64_t)nFrames, memory_order_release);
        return noErr;
    }

    if (inOperationID == kAudioServerPlugInIOOperationReadInput) {
        uint64_t t0 = (inIOCycleInfo->mInputTime.mSampleTime >= 0.0)
            ? (uint64_t)inIOCycleInfo->mInputTime.mSampleTime
            : 0ULL;
        uint64_t lastEnd = atomic_load_explicit(&gLastWriteEndSample, memory_order_acquire);
        // Output silence if no recent writer has populated this sample window
        if (lastEnd == 0 || t0 >= lastEnd || (lastEnd - t0) > kRingBufferFrames) {
            memset(buf, 0, (size_t)nFrames * kBytesPerFrame);
            return noErr;
        }
        uint32_t startIdx = (uint32_t)(t0 & kRingBufferMask);
        uint32_t firstFrames = kRingBufferFrames - startIdx;
        if (firstFrames > nFrames) firstFrames = nFrames;
        memcpy(buf, &gRingBuffer[startIdx * kNumChannels], (size_t)firstFrames * kBytesPerFrame);
        if (nFrames > firstFrames) {
            uint32_t rem = nFrames - firstFrames;
            memcpy(&buf[firstFrames * kNumChannels], &gRingBuffer[0], (size_t)rem * kBytesPerFrame);
        }
        return noErr;
    }

    return noErr;
}

static OSStatus MVC_EndIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID; (void)inOperationID; (void)inIOBufferFrameSize; (void)inIOCycleInfo;
    return noErr;
}

// MARK: - Embedded Self-Test (used by MVCStudioTests via dlsym)

__attribute__((visibility("default")))
OSStatus MVCVirtualMic_SelfTest(void) {
    AudioServerPlugInDriverRef drv = (AudioServerPlugInDriverRef)MVCVirtualMic_Create(NULL, kAudioServerPlugInTypeUUID);
    if (!drv || !(*drv)) return -1;
    AudioServerPlugInDriverInterface* iface = *drv;

    if (iface->Initialize(drv, NULL) != noErr) return -2;

    // Verify device name & 48 kHz sample rate
    AudioObjectPropertyAddress nameAddr = { kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    CFStringRef name = NULL;
    UInt32 outSize = 0;
    if (iface->GetPropertyData(drv, kObjectID_Device, 0, &nameAddr, 0, NULL, sizeof(name), &outSize, &name) != noErr) return -3;
    if (!name || !CFEqual(name, CFSTR(kDevice_Name))) return -4;

    AudioObjectPropertyAddress srAddr = { kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    Float64 sr = 0.0;
    if (iface->GetPropertyData(drv, kObjectID_Device, 0, &srAddr, 0, NULL, sizeof(sr), &outSize, &sr) != noErr) return -5;
    if (sr != kSampleRate) return -6;

    // Verify bit-exact lock-free WriteMix -> ReadInput loopback + silence on unwritten window
    if (iface->StartIO(drv, kObjectID_Device, 1) != noErr) return -7;
    enum { kTestFrames = 480 };
    float tx[kTestFrames * kNumChannels];
    float rx[kTestFrames * kNumChannels];
    for (int i = 0; i < kTestFrames * kNumChannels; ++i) {
        tx[i] = (float)(i % 97) * 0.01f - 0.48f;
        rx[i] = -99.0f;
    }
    AudioServerPlugInIOCycleInfo cycle;
    memset(&cycle, 0, sizeof(cycle));
    cycle.mOutputTime.mSampleTime = 1024.0;
    cycle.mInputTime.mSampleTime  = 1024.0;

    if (iface->DoIOOperation(drv, kObjectID_Device, kObjectID_Stream_Output, 1, kAudioServerPlugInIOOperationWriteMix, kTestFrames, &cycle, tx, NULL) != noErr) {
        iface->StopIO(drv, kObjectID_Device, 1);
        return -8;
    }
    if (iface->DoIOOperation(drv, kObjectID_Device, kObjectID_Stream_Input, 2, kAudioServerPlugInIOOperationReadInput, kTestFrames, &cycle, rx, NULL) != noErr) {
        iface->StopIO(drv, kObjectID_Device, 1);
        return -9;
    }
    for (int i = 0; i < kTestFrames * kNumChannels; ++i) {
        if (rx[i] != tx[i]) {
            iface->StopIO(drv, kObjectID_Device, 1);
            return -10;
        }
    }

    // Future unwritten sample time must yield exact digital silence
    cycle.mInputTime.mSampleTime = 9000.0;
    for (int i = 0; i < kTestFrames * kNumChannels; ++i) rx[i] = 1.0f;
    if (iface->DoIOOperation(drv, kObjectID_Device, kObjectID_Stream_Input, 2, kAudioServerPlugInIOOperationReadInput, kTestFrames, &cycle, rx, NULL) != noErr) {
        iface->StopIO(drv, kObjectID_Device, 1);
        return -11;
    }
    for (int i = 0; i < kTestFrames * kNumChannels; ++i) {
        if (rx[i] != 0.0f) {
            iface->StopIO(drv, kObjectID_Device, 1);
            return -12;
        }
    }
    if (iface->StopIO(drv, kObjectID_Device, 1) != noErr) return -13;
    return noErr;
}
