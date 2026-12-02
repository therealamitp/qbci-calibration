"""Rebuild primary and sensitivity tables and both figures using published predictions."""
from report import main
from sign_sensitivity import analyze

if __name__ == "__main__":
    main()
    analyze()
