// CUDA NPP Box Filter Image Processing
// Applies a GPU-accelerated box filter to a batch of grayscale images
// using the NVIDIA Performance Primitives (NPP) library.
//
// Usage:
//   ./box_filter.exe -i <input_dir> -o <output_dir> -w <filter_width> -h <filter_height> -n <num_images>
//
// Based on NVIDIA NPP sample code and CUDA at Scale course materials.

#include "box_filter.h"

// ----------------------------------------------------------------------------
// Parse command line arguments
// ----------------------------------------------------------------------------
__host__ Config parseCommandLineArguments(int argc, char** argv) {
    Config cfg;
    cfg.inputDir    = "input";
    cfg.outputDir   = "output";
    cfg.filterWidth  = 5;
    cfg.filterHeight = 5;
    cfg.numImages    = 10;

    for (int i = 1; i < argc; i++) {
        std::string opt(argv[i]);
        if (i + 1 < argc) {
            if      (opt == "-i") { cfg.inputDir    = argv[++i]; }
            else if (opt == "-o") { cfg.outputDir   = argv[++i]; }
            else if (opt == "-w") { cfg.filterWidth  = std::stoi(argv[++i]); }
            else if (opt == "-H") { cfg.filterHeight = std::stoi(argv[++i]); }
            else if (opt == "-n") { cfg.numImages    = std::stoi(argv[++i]); }
        }
    }
    return cfg;
}

// ----------------------------------------------------------------------------
// Apply NPP box filter to a single grayscale image on the GPU
// ----------------------------------------------------------------------------
__host__ bool applyBoxFilter(const std::string& inputPath,
                              const std::string& outputPath,
                              int filterWidth, int filterHeight) {
    // Load image using OpenCV
    cv::Mat srcImage = cv::imread(inputPath, cv::IMREAD_GRAYSCALE);
    if (srcImage.empty()) {
        fprintf(stderr, "ERROR: Could not load image: %s\n", inputPath.c_str());
        return false;
    }

    int width  = srcImage.cols;
    int height = srcImage.rows;
    int step   = width * sizeof(Npp8u);

    printf("Processing: %s [%dx%d]\n", inputPath.c_str(), width, height);

    // Allocate device memory
    Npp8u* d_src = nullptr;
    Npp8u* d_dst = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_src), height * step);
    cudaMalloc(reinterpret_cast<void**>(&d_dst), height * step);

    // Copy image to device
    cudaMemcpy(d_src, srcImage.data, height * step, cudaMemcpyHostToDevice);

    // Set up NPP image size and ROI
    NppiSize imageSize = {width, height};
    NppiSize filterSize = {filterWidth, filterHeight};
    NppiPoint anchor   = {filterWidth / 2, filterHeight / 2};
    NppiRect  roi      = {0, 0, width, height};

    // Apply NPP box filter on GPU
    NppStatus status = nppiFilterBoxBorder_8u_C1R(
        d_src, step,
        imageSize,
        {0, 0},
        d_dst, step,
        {width, height},
        filterSize,
        anchor,
        NPP_BORDER_REPLICATE
    );

    if (status != NPP_SUCCESS) {
        fprintf(stderr, "ERROR: NPP filter failed on %s (code %d)\n",
                inputPath.c_str(), status);
        cudaFree(d_src);
        cudaFree(d_dst);
        return false;
    }

    // Copy result back to host
    cv::Mat dstImage(height, width, CV_8UC1);
    cudaMemcpy(dstImage.data, d_dst, height * step, cudaMemcpyDeviceToHost);

    // Save output image
    cv::imwrite(outputPath, dstImage);
    printf("Saved:      %s\n", outputPath.c_str());

    cudaFree(d_src);
    cudaFree(d_dst);
    return true;
}

// ----------------------------------------------------------------------------
// Main entry point
// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
    printf("=== CUDA NPP Box Filter Image Processor ===\n");

    Config cfg = parseCommandLineArguments(argc, argv);

    printf("Configuration:\n");
    printf("  Input directory : %s\n", cfg.inputDir.c_str());
    printf("  Output directory: %s\n", cfg.outputDir.c_str());
    printf("  Filter size     : %dx%d\n", cfg.filterWidth, cfg.filterHeight);
    printf("  Max images      : %d\n\n", cfg.numImages);

    // Create output directory
    std::string mkdirCmd = "mkdir -p " + cfg.outputDir;
    system(mkdirCmd.c_str());

    // Collect input image paths
    std::vector<std::string> imagePaths;
    for (const auto& entry :
         std::filesystem::directory_iterator(cfg.inputDir)) {
        std::string ext = entry.path().extension().string();
        if (ext == ".png" || ext == ".jpg" ||
            ext == ".pgm" || ext == ".bmp") {
            imagePaths.push_back(entry.path().string());
        }
        if ((int)imagePaths.size() >= cfg.numImages) break;
    }

    if (imagePaths.empty()) {
        fprintf(stderr, "ERROR: No images found in %s\n", cfg.inputDir.c_str());
        return EXIT_FAILURE;
    }

    printf("Found %zu image(s) to process.\n\n", imagePaths.size());

    // CUDA timing
    cudaEvent_t startEvent, stopEvent;
    cudaEventCreate(&startEvent);
    cudaEventCreate(&stopEvent);

    int successCount = 0;
    int failCount    = 0;

    cudaEventRecord(startEvent);

    for (int i = 0; i < (int)imagePaths.size(); i++) {
        // Build output filename
        std::filesystem::path p(imagePaths[i]);
        std::string outName = "filtered_" + p.filename().string();
        std::string outPath = cfg.outputDir + "/" + outName;

        bool ok = applyBoxFilter(imagePaths[i], outPath,
                                  cfg.filterWidth, cfg.filterHeight);
        if (ok) successCount++;
        else    failCount++;
    }

    cudaEventRecord(stopEvent);
    cudaEventSynchronize(stopEvent);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, startEvent, stopEvent);

    printf("\n=== Summary ===\n");
    printf("Images processed successfully: %d\n", successCount);
    printf("Images failed                : %d\n", failCount);
    printf("Total GPU time               : %.3f ms\n", ms);
    printf("Average per image            : %.3f ms\n",
           successCount > 0 ? ms / successCount : 0.0f);

    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);
    cudaDeviceReset();

    return (failCount == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
