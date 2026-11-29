"""Compare three compact vision architectures on identical held-out images."""
from labcore import parser, run_experiment, validate

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    validate(args)
    run_experiment("benchmark", args)
