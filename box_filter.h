#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>
#include <filesystem>
#include <cuda_runtime.h>
#include <npp.h>
#include <nppi_filtering_functions.h>
#include <opencv2/opencv.hpp>

// Configuration struct — holds all runtime parameters
struct Config {
    std::string inputDir;
    std::string outputDir;
    int filterWidth;
    int filterHeight;
    int numImages;
};

__host__ Config parseCommandLineArguments(int argc, char** argv);
__host__ bool   applyBoxFilter(const std::string& inputPath,
                                const std::string& outputPath,
                                int filterWidth, int filterHeight);
