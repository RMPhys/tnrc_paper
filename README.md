# A tensor network approach for chaotic time series prediction

Julia and python project to use tensor networks (TN) for chaotic time-series prediction. The codes are an adaptation of the original TN models of the following repositories: [MVMALS](https://github.com/kbatseli/MVMALS) and [SymmetricVolterra](https://github.com/kbatseli/SymmetricVolterra). We also include an echo-state network (ESN) model for benchmarking. The dataset is taken from the original repository [dysts](https://github.com/williamgilpin/dysts), and we used the code of [pysindy](https://github.com/dynamicslab/sindy-addl-examples/blob/30ed6b7c785a60c2fc9115c035e0ba891b0d0e29/examples/16_benchmark_paper.ipynb) (in the notebook `datasets.ipynb`) to select only the 70 models we are interested in.

The scripts `optTN.jl` and `optESN.jl` are used to optimize the models. To run them in the terminal: 
`julia script.jl --metric choose_metric --task choose_task`
where one has to choose between `Wass` and `NMSE` for the metric, and `Memory` and `Memoryless`for the task. The scripts `testTN.jl`, `testESN.jl` are used to obtain the test results from the optimized models. Again, one has to choose the metric and type of task. Finally, the notebook `plots.ipynb` produces the figures of the paper.  

The notebook `test_simmetry.ipynb` contains the numerical simulations of the Appendix B. The script `testTN_theory.jl` is used to generate the TN theory results, and `WassRef.jl` is used to obtain a baseline for the Wasserstein metric, see the manuscript for more details.
