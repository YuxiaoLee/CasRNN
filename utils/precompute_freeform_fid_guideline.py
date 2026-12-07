import sys

from utils.freeform_guideline_tool import main


if __name__ == "__main__":
    sys.argv.insert(1, "build-fid-guideline")
    main()
