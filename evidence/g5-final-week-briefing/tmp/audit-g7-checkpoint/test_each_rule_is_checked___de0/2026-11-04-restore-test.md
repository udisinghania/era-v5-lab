# Restore test, 1 device

```
Team:            07-infrastructure
Owner:           G7 Member B (example-handle)
Lead approval:   example-lead
Question:        Does run B, restored from step 100, give bit-equal loss at steps 101 to 200?
Script:          teams/07-infrastructure/jobs/restore_test/restore_test.py
Command:         python jobs/restore_test/restore_test.py --config jobs/restore_test/config.yaml --run-id g7-restore-test-20261104-01 --device cuda | tee log.txt
Config:          teams/07-infrastructure/jobs/restore_test/config.yaml
Inputs:          synthetic
Hardware:        1 GPU
Max time:        30                                    (TSAI stops the job at this limit)
Precision:       fp32
Measures:        steps with equal loss bits
Expected result: 100 of 100 steps equal
Outputs:         out/*.json, out/*.csv (50 MB or less in total)
Test log:        https://github.com/example/era-v5-lab/actions/runs/1
Run ID:          g7-restore-test-20261104-01
Devices:         1
Log path:        ./out/g7-restore-test-20261104-01/logs/
Checkpoint path: ./out/g7-restore-test-20261104-01/ckpt/
```
