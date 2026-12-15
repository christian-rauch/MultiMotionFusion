/*
 * This file is part of ElasticFusion.
 *
 * Copyright (C) 2015 Imperial College London
 *
 * The use of the code within this file and all code within files that
 * make up the software that is ElasticFusion is permitted for
 * non-commercial purposes only.  The full terms and conditions that
 * apply to the code within this file are detailed within the LICENSE.txt
 * file and at <http://www.imperial.ac.uk/dyson-robotics-lab/downloads/elastic-fusion/elastic-fusion-license/>
 * unless explicitly stated.  By downloading this file you agree to
 * comply with these terms.
 *
 * If you wish to use any of this code for commercial purposes then
 * please email researchcontracts.engineering@imperial.ac.uk.
 *
 */

#include "MainController.h"
#include <cstdlib>

int main(int argc, char* argv[]) {
  // CUDA-OpenGL interop requires the OpenGL context to live on the NVIDIA GPU.
  // On hybrid-GPU systems (PRIME), request NVIDIA render offload before any
  // window/GL context is created. Existing user settings are not overwritten.
  setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 0);
  setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 0);

  MainController mainController(argc, argv);

  mainController.launch();

  return 0;
}
