// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "MVCStudio",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(name: "MVCStudio", targets: ["MVCStudio"]),
    ],
    dependencies: [
        .package(path: "Packages/MVCInference"),
    ],
    targets: [
        .executableTarget(
            name: "MVCStudio",
            dependencies: [
                .product(name: "MVCInference", package: "MVCInference"),
            ],
            path: "Sources/MVCStudio",
        ),
        .testTarget(
            name: "MVCStudioTests",
            dependencies: [
                .product(name: "MVCInference", package: "MVCInference"),
                "MVCStudio",
            ],
            path: "Tests/MVCStudioTests",
        ),
    ],
)
