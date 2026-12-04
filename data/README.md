# NASA C-MAPSS input

Download the **Turbofan Engine Degradation Simulation Data Set** from the [NASA Prognostics Center of Excellence repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) or its [NASA PCoE archive record](https://zenodo.org/records/15346912). Extract `train_FD004.txt`, `test_FD004.txt`, and `RUL_FD004.txt` into `CMAPSSData/` at the repository root. The default path can be overridden with the `CMAPSS_DATA_PATH` environment variable.

The official files used here contain 249 training engines, 248 test engines, and 248 terminal RUL labels. Keep file names and label order unchanged. Raw distributions are kept outside Git tracking.
