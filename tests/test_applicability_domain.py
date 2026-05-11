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
import sys,re,os
import pandas as pd
import numpy as np
from pandas.testing import assert_frame_equal
from numpy import allclose,array_equal
from pytest import approx
import logging
from logging import DEBUG,INFO

this_dir = os.path.dirname(os.path.abspath(__file__))
top_code_dir = os.path.dirname(this_dir)
sys.path.append(top_code_dir)

from rdkit.Chem import MolToInchi,MolFromSmiles
def add_inchis_to_row(row):
    logger = logging.getLogger(__name__)

    mol = MolFromSmiles(row['smiles'])

    if mol is None:
        row['mol_parse_failure'] = True
        return row
    
    inchi = MolToInchi(mol)

    if inchi is None:
        row['mol_parse_failure'] = True
        logger.debug(f"problem molecule={row['smiles']}")
        return row

    row['inchi'] = inchi

    no_stereo_inchi = MolToInchi(mol, "-SNon")

    if no_stereo_inchi is None:
        row['mol_parse_failure'] = True
        return row
    
    row['inchi_non_stereo'] = no_stereo_inchi

    row['mol_parse_failure'] = False

    return row


def get_inputs_for_test_compute_applicability_compound_functions(query_smiles_list,training_set_smiles_list,k=5):
    from rdkit.Chem import MolFromSmiles

    query_mols = [MolFromSmiles(s) for s in query_smiles_list]
    training_set_mols = [MolFromSmiles(s) for s in training_set_smiles_list]

    if not len(training_set_mols) > k:
        raise ValueError(f'Training set must contain at least {k+1} molecules')
    
    return query_mols, training_set_mols


def test_compute_applicability_compound_FOR_expected_outside():
    
    from src.kin.applicability import compute_applicability_compound

    k = 5

    query_smiles = 'O=O'

    training_set_smiles = ['CC','CC[Br]', 'CC(C)C', 'CC(F)C', 'CC(C)C', 'CC(C)F','CC', 'CCN']

    
    query_mols, training_set_mols = get_inputs_for_test_compute_applicability_compound_functions([query_smiles],training_set_smiles,k=k)

    ret_val = compute_applicability_compound(ms_probe = query_mols, ms_ref = training_set_mols,k=k)

    assert isinstance(ret_val,np.ndarray),type(ret_val)
    assert array_equal(ret_val,np.array([False])),ret_val
    

def test_compute_applicability_compound_FOR_expected_inside_due_to_non_duplicate_training_set_match():
    
    from src.kin.applicability import compute_applicability_compound

    k = 5

    query_smiles = 'CC'

    training_set_smiles = ['CC','CC[Br]', 'CC(C)C', 'CC(C)F', 'CCN','CC[F]','CCCCC[Br]']

    
    query_mols, training_set_mols = get_inputs_for_test_compute_applicability_compound_functions([query_smiles],training_set_smiles,k=k)

    ret_val = compute_applicability_compound(ms_probe = query_mols, ms_ref = training_set_mols,k=k)

    assert isinstance(ret_val,np.ndarray),type(ret_val)
    assert array_equal(ret_val,np.array([True])),ret_val

def test_compute_applicability_metadata():

    from src.kin.applicability import compute_applicability_metadata

    cols = ['soil_classification','t']

    df_probe = pd.DataFrame(dict(zip(cols,[['sandy_clay','clay','clay'],[90.0,30.0,1000.0]])))

    df_ref = pd.DataFrame(dict(zip(cols,[['sandy_clay','loam','clay'],[90.0,110.0,30.0]])))

    ret_val = compute_applicability_metadata(df_probe=df_probe,df_ref=df_ref,cols=cols)

    assert isinstance(ret_val,list),type(ret_val)
    assert array_equal(np.asarray(ret_val),np.asarray([True,True,False]))

def test_compute_applicability_combined(caplog):
    #https://docs.pytest.org/en/stable/how-to/logging.html#caplog-fixture

    from src.kin.applicability import compute_applicability


    cols = ['soil_classification','t']

    df_probe = pd.DataFrame(dict(zip(cols,[['sandy_clay','clay','clay'],[90.0,30.0,1000.0]])))

    df_ref = pd.DataFrame(dict(zip(cols,[['sandy_clay','loam','clay','clay','clay','clay','clay'],[90.0,110.0,30.0,100.0,100.0,100.0,100.0]])))

    k = 5

    query_smiles_list = ['CC','O=O','CC']

    training_set_smiles_list = ['CC','CC[Br]', 'CC(C)C', 'CC(C)F', 'CCN','CC[F]','CCCCC[Br]']

    
    df_probe.insert(df_probe.shape[1],'smiles',query_smiles_list)
    df_ref.insert(df_ref.shape[1],'smiles',training_set_smiles_list)

    df_probe = df_probe.apply(add_inchis_to_row,axis=1)
    df_ref = df_ref.apply(add_inchis_to_row,axis=1)

    ret_val = compute_applicability(df_probe=df_probe,df_ref=df_ref,cols=cols,k=k)['applicability'].tolist()

    assert isinstance(ret_val,list),type(ret_val)
    assert array_equal(np.asarray(ret_val),np.asarray([True,False,False]))

    cmpd_ret_val = compute_applicability(df_probe=df_probe,df_ref=df_ref,cols=cols,k=k)['compound_applicability'].tolist()
    assert array_equal(np.asarray(cmpd_ret_val),np.asarray([True,False,True]))

    meta_ret_val = compute_applicability(df_probe=df_probe,df_ref=df_ref,cols=cols,k=k)['metadata_applicability'].tolist()
    assert array_equal(np.asarray(meta_ret_val),np.asarray([True,True,False]))

#logger = logging.getLogger(__name__)
#########
#Get logging messages to go to sys.stdout:
#https://docs.python.org/3/library/logging.html
#https://docs.python.org/3/library/logging.handlers.html#logging.StreamHandler
#https://docs.python.org/3/library/logging.html#logging.Logger.setLevel
#logger.setLevel(DEBUG)
#logging_handler = logging.StreamHandler(sys.stdout)
#logger.addHandler(logging_handler)
#logging.basicConfig(filename=sys.stdout, level=DEBUG,filemode='w',force=True)