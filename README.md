# A tensor network approach for chaotic time series
prediction

Julia and python project to use tensor networks (TN) for chaotic time-series prediction. The codes are an adaptation of the original TN models of the following repositories: [MVMALS](https://github.com/kbatseli/MVMALS) and [SymmetricVolterra](https://github.com/kbatseli/SymmetricVolterra). We also include some echo-state network (ESN) models for benchmarking. The dataset is taken from the original repository [dysts](https://github.com/williamgilpin/dysts), and we used the code of [pysindy](https://github.com/dynamicslab/pysindy/blob/master/examples/16_noise_robustness/16_benchmark_paper.ipynb) (in the notebook `datasets.ipynb`) to select only the 70 models we are interested in.

The scripts `optTN.jl` and `optESN.jl` are used to optimize the models. The notebooks `main_TN.ipynb` and `main_ESN.ipynb` are used to obtain the test results from the optimized models. Finally, the notebook `plots.ipynb` produces the figures of the paper.  

The notebook `test_simmetry.ipynb` contains the numerical simulations of the Appendix. 
