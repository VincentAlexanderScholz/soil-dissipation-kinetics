######################################
# MIT License

# Copyright (c) 2025-2026 Syngenta
#Contact richard.marchese_robinson [at] syngenta.com

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
######################################
import os,sys,re
import pandas as pd
from rdkit.Chem import MolToInchi,MolFromSmiles
import rdkit
from collections import defaultdict

ppdb_local_download_dir = os.environ['ppdb_local_download_dir']

ppdb_download_file = os.path.sep.join([ppdb_local_download_dir,'PPDB-BPDB_Syngenta_25-11-03.xlsx'])

ppdb_smiles_file = os.path.sep.join([ppdb_local_download_dir,'ppdb_unique_SMILES.csv'])

def get_all_ppdb_smiles(ppdb_download_file):

    all_sheet_names = list(pd.read_excel(ppdb_download_file,sheet_name=None,engine='openpyxl').keys())

    all_ppdb_smiles = []

    for sheet_name in all_sheet_names:
        df = pd.read_excel(ppdb_download_file,sheet_name=sheet_name,engine='openpyxl',skiprows=0)

        if 'Canonical SMILES' in df.columns.values.tolist():
            all_ppdb_smiles += df['Canonical SMILES'].tolist()
        else:
            print(f'No SMILES in this sheet: {sheet_name}')
            print(f'df.columns.values.tolist()={df.columns.values.tolist()}')
    
    return all_ppdb_smiles

def add_inchi_to_row(row):
    smiles = row['Canonical SMILES']

    try:
        mol = MolFromSmiles(smiles)
        row['INCHI'] = MolToInchi(mol)
    except Exception:
        row['INCHI'] = None
    
    return row


def find_unique_smiles_based_on_inchis(all_ppdb_smiles):

    df = pd.DataFrame({'Canonical SMILES':all_ppdb_smiles})

    df = df.apply(add_inchi_to_row,axis=1)

    df = df.dropna()

    print(f'Dropped {len(all_ppdb_smiles) - df.shape[0]} molecules during computation of InChIs using rdkit version {rdkit.__version__}.')

    df = df.drop_duplicates(subset=['INCHI'])

    print(f'Dropped {len(all_ppdb_smiles) - df.shape[0]} molecules during computation of InChIs or removing duplicate InChIs using rdkit version {rdkit.__version__}.')

    all_ppdb_unique_smiles = df['Canonical SMILES'].tolist()

    assert len(all_ppdb_unique_smiles)==len(set(all_ppdb_unique_smiles))

    return all_ppdb_unique_smiles


def main():
    print('THE START')

    all_ppdb_smiles = get_all_ppdb_smiles(ppdb_download_file)

    all_ppdb_unique_smiles = find_unique_smiles_based_on_inchis(all_ppdb_smiles)

    df = pd.DataFrame({'csn':[f'ppdb-{i}' for i in range(len(all_ppdb_unique_smiles))],'smiles':all_ppdb_unique_smiles})

    df.to_csv(ppdb_smiles_file,index=False)


    print('THE END')

    return 0

if __name__ == '__main__':
    sys.exit(main())