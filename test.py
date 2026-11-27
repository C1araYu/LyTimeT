"""Evaluate a video configuration, or show CUDA availability with no arguments."""
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        from lytime_paper.entrypoints import dispatch_evaluation
        if not dispatch_evaluation(argv):
            raise ValueError("Use eval.py for existing CNN configurations; test.py accepts vit-tide/vit-tide-2 configurations")
        return
    import torch
    print(torch.cuda.is_available())
    print(torch.cuda.device_count())
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))


if __name__ == '__main__':
    main()
