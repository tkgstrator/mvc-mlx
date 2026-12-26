// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "MVCInference",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(name: "MVCInference", targets: ["MVCInference"]),
    ],
    dependencies: [
        // 0.31.3 supports both Xcode 16.4 (macOS 15 CI / Swift 6.1) and Xcode 26/27 (Swift 6.3)
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.30.6" ..< "0.31.4"),
    ],
    targets: [
        .target(
            name: "MVCInference",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ],
        ),
        .testTarget(
            name: "MVCInferenceTests",
            dependencies: ["MVCInference"],
        ),
    ],
)
