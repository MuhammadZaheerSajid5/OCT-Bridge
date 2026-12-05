# Post-hoc Inference Ablation

| variant          |   OCT2017_Accuracy |   OCT2017_MacroF1 |   OCTC8_Accuracy |   OCTC8_MacroF1 |
|:-----------------|-------------------:|------------------:|-----------------:|----------------:|
| Full OCT-Bridge  |               91.7 |             91.59 |            94.64 |           94.64 |
| No NAR           |               91.6 |             91.49 |            94.64 |           94.65 |
| No BREM          |               68.1 |             60.25 |            83.36 |           78.99 |
| No NAR + No BREM |               68   |             60.15 |            83.25 |           79.39 |

Note: This is a no-retraining inference-time necessity test. NAR and BREM are bypassed after training. It is not equivalent to training each architectural variant from scratch. Prototype Transport and Counterfactual Style Intervention are training-only objectives and cannot be ablated fairly from a fixed checkpoint.
