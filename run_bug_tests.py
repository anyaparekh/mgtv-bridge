import torch
from test_mlp_model import run_verification
from BuggyMLP import BuggyParallelMLP

def main():
    bugs = ["none", "seed_mismatch", "missing_allreduce", "double_bias", "wrong_shard_axis", "dtype_drift", "wrong_batch_slice"]
    
    for bug in bugs:
        try:
            success, diff = run_verification(p_model_class=BuggyParallelMLP, bug_type=bug)
            if bug == "none" and success:
                status = "HAPPY CASE PASSED" if success else "HAPPY CASE FAILED"
            else:
                status = "BUG NOT DETECTED" if success else "BUG DETECTED"
            if torch.distributed.get_rank() == 0:
                print(f"BUG: {bug} | RESULT: {status} (Diff: {diff})")
        except Exception as e:
            if torch.distributed.get_rank() == 0:
                print(f"BUG: {bug} | RESULT: CRASH")

if __name__ == "__main__":
    main()