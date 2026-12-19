import SwiftUI

@main
struct MVCStudioApp: App {
    @StateObject private var vm = StudioViewModel()

    var body: some Scene {
        WindowGroup("MVC-MLX") {
            RootShellView(vm: vm)
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 820, height: 640)

        Settings {
            SettingsView(vm: vm, embedded: false)
                .studioNotifications(vm: vm, placement: .auxiliaryWindow)
        }
    }
}
