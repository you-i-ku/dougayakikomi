import sys
import subprocess

try:
    import pypdf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "pypdf", "--quiet"])
    import pypdf

try:
    reader = pypdf.PdfReader(sys.argv[1])
    for i in range(min(2, len(reader.pages))):
        print(f"--- Page {i+1} ---")
        print(reader.pages[i].extract_text()[:1000]) # Get layout details
except Exception as e:
    print(f"Error extracting text: {e}")
