IBDMDB - INITIAL PYTHON EDA
============================

Put these files in the SAME folder as:

    hmp2_metadata_2018-08-20.csv
    dysbiosis_scores.tsv
    taxonomic_profiles_3.tsv.gz

Recommended structure:

    IBDMDB/
        01_inspect_all.py
        02_metadata_eda.py
        03_mgx_structure.py
        requirements.txt
        hmp2_metadata_2018-08-20.csv
        dysbiosis_scores.tsv
        taxonomic_profiles_3.tsv.gz

Windows / PowerShell
--------------------

1) Open the IBDMDB folder in VS Code.

2) Open Terminal -> New Terminal.

3) Create virtual environment:

    py -m venv .venv

4) Activate:

    .\.venv\Scripts\Activate.ps1

If PowerShell blocks activation, use Command Prompt instead:

    .venv\Scripts\activate.bat

5) Install packages:

    python -m pip install --upgrade pip
    pip install -r requirements.txt

6) FIRST RUN ONLY:

    python 01_inspect_all.py

Send the terminal output to ChatGPT.

7) Then run:

    python 02_metadata_eda.py

This creates an `eda_output` folder with CSV summaries and PNG plots.

8) Then run:

    python 03_mgx_structure.py

Send that terminal output too.

IMPORTANT
---------

Do not merge or preprocess the MGX data manually yet.

The purpose of these three scripts is to determine:
- exact metadata structure
- patient/timepoint coverage
- exact MGX orientation
- shared sample identifiers
- whether MGX is taxa x samples or samples x taxa

After these outputs, the next script should build the patient x time x microbiome table using the ACTUAL structure of this dataset.
