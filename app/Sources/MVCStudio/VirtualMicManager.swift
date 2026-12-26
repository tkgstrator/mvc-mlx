import AppKit
import CoreAudio
import Foundation

/// Manages the bundled `MVCVirtualMic.driver` CoreAudio HAL AudioServerPlugIn.
/// Installs to `/Library/Audio/Plug-Ins/HAL/` so OBS, Discord, Zoom, etc. can
/// directly select "MVC-MLX Audio" as a microphone without third-party drivers.
public enum VirtualMicManager {
    public static let deviceUID = "com.mvcmlx.virtualmic.device"
    public static let deviceName = "MVC-MLX Virtual Mic"
    public static let driverBundleName = "MVCVirtualMic.driver"
    public static let halDirectoryPath = "/Library/Audio/Plug-Ins/HAL"
    public static let installedDriverPath = "\(halDirectoryPath)/\(driverBundleName)"

    public static var bundledDriverURL: URL? {
        let bundleURL = Bundle.main.bundleURL
        let candidates = [
            bundleURL.appendingPathComponent("Contents/Library/Audio/\(driverBundleName)"),
            bundleURL.appendingPathComponent("Contents/Resources/\(driverBundleName)"),
        ]
        for u in candidates where FileManager.default.fileExists(atPath: u.path) {
            return u
        }
        return nil
    }

    public static var isInstalledOnDisk: Bool {
        FileManager.default.fileExists(atPath: installedDriverPath)
    }

    public static func activeDevice(in devices: [AudioDeviceInfo]) -> AudioDeviceInfo? {
        devices.first { $0.uid == deviceUID || $0.name == deviceName }
    }

    /// Copies the bundled CoreAudio driver into `/Library/Audio/Plug-Ins/HAL/` and restarts `coreaudiod`.
    public static func install() throws {
        guard let srcURL = bundledDriverURL else {
            throw NSError(
                domain: "MVCStudio",
                code: 301,
                userInfo: [NSLocalizedDescriptionKey: "アプリ内に \(driverBundleName) が見つかりません。"],
            )
        }
        let src = shellQuote(srcURL.path)
        let dstDir = shellQuote(halDirectoryPath)
        let dst = shellQuote(installedDriverPath)
        let cmd = """
        mkdir -p \(dstDir) && \
        rm -rf \(dst) && \
        cp -R \(src) \(dst) && \
        xattr -cr \(dst) 2>/dev/null || true; \
        chown -R root:wheel \(dst) && \
        chmod -R 755 \(dst) && \
        killall -9 coreaudiod 2>/dev/null || true
        """
        try runAdminShell(cmd)
    }

    /// Removes `/Library/Audio/Plug-Ins/HAL/MVCVirtualMic.driver` and restarts `coreaudiod`.
    public static func uninstall() throws {
        let dst = shellQuote(installedDriverPath)
        let cmd = """
        rm -rf \(dst) && \
        killall -9 coreaudiod 2>/dev/null || true
        """
        try runAdminShell(cmd)
    }

    private static func shellQuote(_ path: String) -> String {
        "'" + path.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private static func runAdminShell(_ shellCommand: String) throws {
        let escaped = shellCommand
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        let source = "do shell script \"\(escaped)\" with administrator privileges"
        guard let script = NSAppleScript(source: source) else {
            throw NSError(domain: "MVCStudio", code: 302, userInfo: [NSLocalizedDescriptionKey: "AppleScript の初期化に失敗しました。"])
        }
        var errDict: NSDictionary?
        _ = script.executeAndReturnError(&errDict)
        if let errDict {
            throw error(fromAppleScriptErrorInfo: errDict)
        }
    }

    /// AppleScript `userCanceledErr` (-128): the user dismissed the administrator password prompt.
    static let appleScriptUserCanceledCode = -128

    /// Maps an `NSAppleScript` error dictionary to a Swift error. A user-cancelled password prompt
    /// becomes `CancellationError` so callers can stay completely silent.
    static func error(fromAppleScriptErrorInfo info: NSDictionary) -> Error {
        let code = (info[NSAppleScript.errorNumber] as? NSNumber)?.intValue
        if code == appleScriptUserCanceledCode {
            return CancellationError()
        }
        let msg = (info[NSAppleScript.errorMessage] as? String) ?? "管理者権限での実行に失敗しました。"
        return NSError(domain: "MVCStudio", code: 303, userInfo: [NSLocalizedDescriptionKey: msg])
    }
}
