## E1 Measured proteins: 95% interval coverage by resampling scheme

|                        |   mean |   mc_se |   reps |   mean_se |   true_sd |   se_ratio |
|:-----------------------|-------:|--------:|-------:|----------:|----------:|-----------:|
| ('cells', 'd')         |  0.318 |   0.02  |    200 |     0.005 |      0.03 |      0.176 |
| ('cells', 'logr')      |  0.526 |   0.019 |    200 |     0.004 |      0.01 |      0.364 |
| ('block_100', 'd')     |  0.466 |   0.024 |    200 |     0.008 |      0.03 |      0.269 |
| ('block_100', 'logr')  |  0.624 |   0.019 |    200 |     0.004 |      0.01 |      0.447 |
| ('block_250', 'd')     |  0.696 |   0.024 |    200 |     0.014 |      0.03 |      0.464 |
| ('block_250', 'logr')  |  0.778 |   0.016 |    200 |     0.006 |      0.01 |      0.631 |
| ('block_500', 'd')     |  0.848 |   0.02  |    200 |     0.02  |      0.03 |      0.658 |
| ('block_500', 'logr')  |  0.872 |   0.013 |    200 |     0.008 |      0.01 |      0.782 |
| ('block_1000', 'd')    |  0.9   |   0.017 |    200 |     0.024 |      0.03 |      0.786 |
| ('block_1000', 'logr') |  0.91  |   0.01  |    200 |     0.008 |      0.01 |      0.863 |
| ('block_2000', 'd')    |  0.914 |   0.016 |    200 |     0.025 |      0.03 |      0.849 |
| ('block_2000', 'logr') |  0.918 |   0.01  |    200 |     0.009 |      0.01 |      0.905 |

## E2 Leave one protein out: 90% interval coverage of the true value, and of the estimate (the only version checkable on real data)

|                                                          |   true_cover |   mc_se |   reps |   observable_cover |   width |
|:---------------------------------------------------------|-------------:|--------:|-------:|-------------------:|--------:|
| ('close', 'correct', 'd', 'cov', 'halfnormal')           |        0.914 |   0.006 |    200 |              0.924 |   0.145 |
| ('close', 'correct', 'd', 'cov', 'uniform')              |        0.916 |   0.006 |    200 |              0.922 |   0.144 |
| ('close', 'correct', 'd', 'indep', 'halfnormal')         |        0.749 |   0.012 |    200 |              0.912 |   0.1   |
| ('close', 'correct', 'd', 'indep', 'uniform')            |        0.761 |   0.011 |    200 |              0.92  |   0.103 |
| ('close', 'correct', 'logr', 'cov', 'halfnormal')        |        0.892 |   0.008 |    200 |              0.916 |   0.048 |
| ('close', 'correct', 'logr', 'cov', 'uniform')           |        0.9   |   0.008 |    200 |              0.917 |   0.048 |
| ('close', 'correct', 'logr', 'indep', 'halfnormal')      |        0.761 |   0.014 |    200 |              0.91  |   0.035 |
| ('close', 'correct', 'logr', 'indep', 'uniform')         |        0.797 |   0.011 |    200 |              0.926 |   0.037 |
| ('close', 'misspecified', 'd', 'cov', 'halfnormal')      |        0.8   |   0     |    200 |              0.8   |   1.738 |
| ('close', 'misspecified', 'd', 'cov', 'uniform')         |        0.8   |   0     |    200 |              0.8   |   1.793 |
| ('close', 'misspecified', 'd', 'indep', 'halfnormal')    |        0.8   |   0     |    200 |              0.8   |   1.733 |
| ('close', 'misspecified', 'd', 'indep', 'uniform')       |        0.8   |   0     |    200 |              0.8   |   1.788 |
| ('close', 'misspecified', 'logr', 'cov', 'halfnormal')   |        0.8   |   0     |    200 |              0.8   |   1.061 |
| ('close', 'misspecified', 'logr', 'cov', 'uniform')      |        0.8   |   0     |    200 |              0.8   |   1.074 |
| ('close', 'misspecified', 'logr', 'indep', 'halfnormal') |        0.8   |   0     |    200 |              0.8   |   1.061 |
| ('close', 'misspecified', 'logr', 'indep', 'uniform')    |        0.8   |   0     |    200 |              0.8   |   1.073 |
| ('main', 'correct', 'd', 'cov', 'halfnormal')            |        0.921 |   0.004 |    200 |              0.918 |   1.966 |
| ('main', 'correct', 'd', 'cov', 'uniform')               |        0.928 |   0.004 |    200 |              0.925 |   2.053 |
| ('main', 'correct', 'd', 'indep', 'halfnormal')          |        0.918 |   0.004 |    200 |              0.919 |   1.963 |
| ('main', 'correct', 'd', 'indep', 'uniform')             |        0.927 |   0.004 |    200 |              0.927 |   2.051 |
| ('main', 'correct', 'logr', 'cov', 'halfnormal')         |        0.916 |   0.004 |    200 |              0.914 |   1.226 |
| ('main', 'correct', 'logr', 'cov', 'uniform')            |        0.916 |   0.004 |    200 |              0.917 |   1.249 |
| ('main', 'correct', 'logr', 'indep', 'halfnormal')       |        0.916 |   0.004 |    200 |              0.915 |   1.226 |
| ('main', 'correct', 'logr', 'indep', 'uniform')          |        0.916 |   0.004 |    200 |              0.917 |   1.248 |
| ('main', 'misspecified', 'd', 'cov', 'halfnormal')       |        0.902 |   0.004 |    200 |              0.897 |   2.516 |
| ('main', 'misspecified', 'd', 'cov', 'uniform')          |        0.914 |   0.004 |    200 |              0.912 |   2.689 |
| ('main', 'misspecified', 'd', 'indep', 'halfnormal')     |        0.9   |   0.004 |    200 |              0.897 |   2.511 |
| ('main', 'misspecified', 'd', 'indep', 'uniform')        |        0.914 |   0.004 |    200 |              0.912 |   2.686 |
| ('main', 'misspecified', 'logr', 'cov', 'halfnormal')    |        0.912 |   0.004 |    200 |              0.914 |   1.55  |
| ('main', 'misspecified', 'logr', 'cov', 'uniform')       |        0.914 |   0.004 |    200 |              0.915 |   1.592 |
| ('main', 'misspecified', 'logr', 'indep', 'halfnormal')  |        0.912 |   0.004 |    200 |              0.914 |   1.549 |
| ('main', 'misspecified', 'logr', 'indep', 'uniform')     |        0.915 |   0.004 |    200 |              0.914 |   1.592 |

## E2 Check: proteins (of 10) whose estimate falls in its leave one out interval

|                                            |   mean_covered |   frac_ge9 |   frac_ge8 |
|:-------------------------------------------|---------------:|-----------:|-----------:|
| ('close', 'correct', 'd', 'cov')           |          9.235 |      0.945 |      1     |
| ('close', 'correct', 'd', 'indep')         |          9.12  |      0.86  |      1     |
| ('close', 'correct', 'logr', 'cov')        |          9.155 |      0.865 |      0.995 |
| ('close', 'correct', 'logr', 'indep')      |          9.1   |      0.875 |      1     |
| ('close', 'misspecified', 'd', 'cov')      |          8     |      0     |      1     |
| ('close', 'misspecified', 'd', 'indep')    |          8     |      0     |      1     |
| ('close', 'misspecified', 'logr', 'cov')   |          8     |      0     |      1     |
| ('close', 'misspecified', 'logr', 'indep') |          8     |      0     |      1     |
| ('main', 'correct', 'd', 'cov')            |          9.18  |      0.905 |      1     |
| ('main', 'correct', 'd', 'indep')          |          9.19  |      0.91  |      1     |
| ('main', 'correct', 'logr', 'cov')         |          9.145 |      0.91  |      1     |
| ('main', 'correct', 'logr', 'indep')       |          9.15  |      0.915 |      1     |
| ('main', 'misspecified', 'd', 'cov')       |          8.97  |      0.82  |      1     |
| ('main', 'misspecified', 'd', 'indep')     |          8.97  |      0.82  |      1     |
| ('main', 'misspecified', 'logr', 'cov')    |          9.14  |      0.92  |      1     |
| ('main', 'misspecified', 'logr', 'indep')  |          9.135 |      0.915 |      1     |

## E2 Misspecified: true coverage by held out protein kind (half normal prior)

|                                   |   mean |   mc_se |   reps |
|:----------------------------------|-------:|--------:|-------:|
| ('close', 'd', 'cov', False)      |  1     |   0     |    200 |
| ('close', 'd', 'cov', True)       |  0     |   0     |    200 |
| ('close', 'd', 'indep', False)    |  1     |   0     |    200 |
| ('close', 'd', 'indep', True)     |  0     |   0     |    200 |
| ('close', 'logr', 'cov', False)   |  1     |   0     |    200 |
| ('close', 'logr', 'cov', True)    |  0     |   0     |    200 |
| ('close', 'logr', 'indep', False) |  1     |   0     |    200 |
| ('close', 'logr', 'indep', True)  |  0     |   0     |    200 |
| ('main', 'd', 'cov', False)       |  0.958 |   0.004 |    200 |
| ('main', 'd', 'cov', True)        |  0.675 |   0.02  |    200 |
| ('main', 'd', 'indep', False)     |  0.957 |   0.004 |    200 |
| ('main', 'd', 'indep', True)      |  0.675 |   0.02  |    200 |
| ('main', 'logr', 'cov', False)    |  0.962 |   0.004 |    200 |
| ('main', 'logr', 'cov', True)     |  0.712 |   0.018 |    200 |
| ('main', 'logr', 'indep', False)  |  0.962 |   0.004 |    200 |
| ('main', 'logr', 'indep', True)   |  0.71  |   0.018 |    200 |

## E3 Unmeasured protein from all 10: 90% interval coverage of its general value (exact) and of what it would read on this slide

|                                                                           |   cover_general |   se_general |   reps |   cover_slide |   se_slide |   width |   tau_median |
|:--------------------------------------------------------------------------|----------------:|-------------:|-------:|--------------:|-----------:|--------:|-------------:|
| ('close', 'correct', 'd', 'cov', 'halfnormal', 'surface')                 |           0.913 |        0.007 |    200 |         0.955 |      0.015 |   0.141 |        0.03  |
| ('close', 'correct', 'd', 'cov', 'uniform', 'surface')                    |           0.913 |        0.007 |    200 |         0.95  |      0.015 |   0.141 |        0.033 |
| ('close', 'correct', 'd', 'indep', 'halfnormal', 'surface')               |           0.739 |        0.015 |    200 |         0.805 |      0.028 |   0.097 |        0.02  |
| ('close', 'correct', 'd', 'indep', 'uniform', 'surface')                  |           0.753 |        0.014 |    200 |         0.83  |      0.027 |   0.099 |        0.023 |
| ('close', 'correct', 'logr', 'cov', 'halfnormal', 'surface')              |           0.901 |        0.009 |    200 |         0.925 |      0.019 |   0.047 |        0.01  |
| ('close', 'correct', 'logr', 'cov', 'uniform', 'surface')                 |           0.904 |        0.009 |    200 |         0.92  |      0.019 |   0.047 |        0.011 |
| ('close', 'correct', 'logr', 'indep', 'halfnormal', 'surface')            |           0.753 |        0.016 |    200 |         0.795 |      0.029 |   0.034 |        0.01  |
| ('close', 'correct', 'logr', 'indep', 'uniform', 'surface')               |           0.787 |        0.013 |    200 |         0.83  |      0.027 |   0.036 |        0.008 |
| ('close', 'misspecified', 'd', 'cov', 'halfnormal', 'intracellular')      |           0.781 |        0.022 |    200 |         0.825 |      0.027 |   1.703 |        0.461 |
| ('close', 'misspecified', 'd', 'cov', 'halfnormal', 'surface')            |           1     |        0     |    200 |         1     |      0     |   1.703 |        0.461 |
| ('close', 'misspecified', 'd', 'cov', 'uniform', 'intracellular')         |           0.853 |        0.018 |    200 |         0.9   |      0.021 |   1.746 |        0.467 |
| ('close', 'misspecified', 'd', 'cov', 'uniform', 'surface')               |           1     |        0     |    200 |         1     |      0     |   1.746 |        0.467 |
| ('close', 'misspecified', 'd', 'indep', 'halfnormal', 'intracellular')    |           0.779 |        0.022 |    200 |         0.84  |      0.026 |   1.7   |        0.461 |
| ('close', 'misspecified', 'd', 'indep', 'halfnormal', 'surface')          |           1     |        0     |    200 |         1     |      0     |   1.7   |        0.461 |
| ('close', 'misspecified', 'd', 'indep', 'uniform', 'intracellular')       |           0.857 |        0.019 |    200 |         0.905 |      0.021 |   1.744 |        0.467 |
| ('close', 'misspecified', 'd', 'indep', 'uniform', 'surface')             |           1     |        0     |    200 |         1     |      0     |   1.744 |        0.467 |
| ('close', 'misspecified', 'logr', 'cov', 'halfnormal', 'intracellular')   |           0.991 |        0.003 |    200 |         0.995 |      0.005 |   1.037 |        0.28  |
| ('close', 'misspecified', 'logr', 'cov', 'halfnormal', 'surface')         |           1     |        0     |    200 |         1     |      0     |   1.037 |        0.28  |
| ('close', 'misspecified', 'logr', 'cov', 'uniform', 'intracellular')      |           0.995 |        0.002 |    200 |         1     |      0     |   1.046 |        0.28  |
| ('close', 'misspecified', 'logr', 'cov', 'uniform', 'surface')            |           1     |        0     |    200 |         1     |      0     |   1.046 |        0.28  |
| ('close', 'misspecified', 'logr', 'indep', 'halfnormal', 'intracellular') |           0.991 |        0.003 |    200 |         1     |      0     |   1.036 |        0.28  |
| ('close', 'misspecified', 'logr', 'indep', 'halfnormal', 'surface')       |           1     |        0     |    200 |         1     |      0     |   1.036 |        0.28  |
| ('close', 'misspecified', 'logr', 'indep', 'uniform', 'intracellular')    |           0.995 |        0.002 |    200 |         0.995 |      0.005 |   1.046 |        0.28  |
| ('close', 'misspecified', 'logr', 'indep', 'uniform', 'surface')          |           1     |        0     |    200 |         1     |      0     |   1.046 |        0.28  |
| ('main', 'correct', 'd', 'cov', 'halfnormal', 'surface')                  |           0.911 |        0.005 |    200 |         0.93  |      0.018 |   1.928 |        0.511 |
| ('main', 'correct', 'd', 'cov', 'uniform', 'surface')                     |           0.919 |        0.005 |    200 |         0.93  |      0.018 |   1.997 |        0.523 |
| ('main', 'correct', 'd', 'indep', 'halfnormal', 'surface')                |           0.911 |        0.005 |    200 |         0.93  |      0.018 |   1.925 |        0.511 |
| ('main', 'correct', 'd', 'indep', 'uniform', 'surface')                   |           0.918 |        0.005 |    200 |         0.93  |      0.018 |   1.994 |        0.523 |
| ('main', 'correct', 'logr', 'cov', 'halfnormal', 'surface')               |           0.917 |        0.006 |    200 |         0.93  |      0.018 |   1.198 |        0.321 |
| ('main', 'correct', 'logr', 'cov', 'uniform', 'surface')                  |           0.919 |        0.006 |    200 |         0.935 |      0.017 |   1.214 |        0.322 |
| ('main', 'correct', 'logr', 'indep', 'halfnormal', 'surface')             |           0.917 |        0.006 |    200 |         0.93  |      0.018 |   1.197 |        0.321 |
| ('main', 'correct', 'logr', 'indep', 'uniform', 'surface')                |           0.92  |        0.005 |    200 |         0.94  |      0.017 |   1.215 |        0.322 |
| ('main', 'misspecified', 'd', 'cov', 'halfnormal', 'intracellular')       |           0.768 |        0.012 |    200 |         0.79  |      0.029 |   2.476 |        0.686 |
| ('main', 'misspecified', 'd', 'cov', 'halfnormal', 'surface')             |           0.956 |        0.004 |    200 |         0.975 |      0.011 |   2.476 |        0.686 |
| ('main', 'misspecified', 'd', 'cov', 'uniform', 'intracellular')          |           0.796 |        0.012 |    200 |         0.815 |      0.028 |   2.616 |        0.712 |
| ('main', 'misspecified', 'd', 'cov', 'uniform', 'surface')                |           0.963 |        0.004 |    200 |         0.975 |      0.011 |   2.616 |        0.712 |
| ('main', 'misspecified', 'd', 'indep', 'halfnormal', 'intracellular')     |           0.769 |        0.012 |    200 |         0.79  |      0.029 |   2.475 |        0.681 |
| ('main', 'misspecified', 'd', 'indep', 'halfnormal', 'surface')           |           0.956 |        0.004 |    200 |         0.975 |      0.011 |   2.475 |        0.681 |
| ('main', 'misspecified', 'd', 'indep', 'uniform', 'intracellular')        |           0.796 |        0.012 |    200 |         0.81  |      0.028 |   2.614 |        0.712 |
| ('main', 'misspecified', 'd', 'indep', 'uniform', 'surface')              |           0.962 |        0.004 |    200 |         0.975 |      0.011 |   2.614 |        0.712 |
| ('main', 'misspecified', 'logr', 'cov', 'halfnormal', 'intracellular')    |           0.784 |        0.012 |    200 |         0.795 |      0.029 |   1.515 |        0.411 |
| ('main', 'misspecified', 'logr', 'cov', 'halfnormal', 'surface')          |           0.957 |        0.005 |    200 |         0.965 |      0.013 |   1.515 |        0.411 |
| ('main', 'misspecified', 'logr', 'cov', 'uniform', 'intracellular')       |           0.795 |        0.012 |    200 |         0.8   |      0.028 |   1.549 |        0.418 |
| ('main', 'misspecified', 'logr', 'cov', 'uniform', 'surface')             |           0.96  |        0.004 |    200 |         0.965 |      0.013 |   1.549 |        0.418 |
| ('main', 'misspecified', 'logr', 'indep', 'halfnormal', 'intracellular')  |           0.785 |        0.012 |    200 |         0.795 |      0.029 |   1.516 |        0.411 |
| ('main', 'misspecified', 'logr', 'indep', 'halfnormal', 'surface')        |           0.957 |        0.005 |    200 |         0.965 |      0.013 |   1.516 |        0.411 |
| ('main', 'misspecified', 'logr', 'indep', 'uniform', 'intracellular')     |           0.795 |        0.012 |    200 |         0.8   |      0.028 |   1.549 |        0.418 |
| ('main', 'misspecified', 'logr', 'indep', 'uniform', 'surface')           |           0.96  |        0.004 |    200 |         0.965 |      0.013 |   1.549 |        0.418 |
