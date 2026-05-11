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
import sys,re,os,glob,time
from shutil import rmtree
import logging
from logging import DEBUG,INFO,ERROR
import subprocess
from subprocess import CalledProcessError
import pandas as pd
import itertools
from collections import defaultdict
from pathlib import Path

#-------------------------
from basic_utils import get_per_x_field_rep_stats_for_y_field_vals
#-------------------------

base_name_this_file = os.path.basename(os.path.abspath(__file__))

#=====================================================
dir_of_this_file = os.path.dirname(os.path.abspath(__file__))
vienna_soil_time_course_project_local_folder = os.path.dirname(os.path.dirname(dir_of_this_file))
if not os.path.basename(vienna_soil_time_course_project_local_folder) == 'soil-time-course': raise Exception(f'This script will only be able to import get_meta_data_dict() if it is located in the scripts/time_split_evaluation directory of the soil-time-course repo! \n Currently it is located here: {dir_of_this_file} \n The correspondingly estimated vienna_soil_time_course_project_local_folder = {vienna_soil_time_course_project_local_folder} \n The relative name of the local project folder is: {os.path.basename(vienna_soil_time_course_project_local_folder)}')
sys.path.append(vienna_soil_time_course_project_local_folder)
from src.kin._predict import get_meta_data_dict
#raise Exception(f'Practice : list(get_meta_data_dict().values())[4] = {list(get_meta_data_dict().values())[4]}, list(get_meta_data_dict().values())[0] = {list(get_meta_data_dict().values())[0]}')
from src.kin.preprocessing import calc_c0
#======================================================


vienna_soil_ext_data_local_folder = os.environ['vienna_soil_ext_data_local_folder']

top_data_dir = os.path.dirname(vienna_soil_ext_data_local_folder)

prep_vienna_soil_ext_data_local_folder = os.path.sep.join([top_data_dir,'prepared_vienna_soil_ext_data'])

checkpoints_top_dir = os.path.sep.join([top_data_dir,'checkpoints'])

vienna_train_val_test_files_local_folder = os.environ['vienna_train_val_test_files_local_folder']

raw_train_csv = os.path.sep.join([vienna_train_val_test_files_local_folder,'train_raw.csv'])
prep_train_file = os.path.sep.join([vienna_train_val_test_files_local_folder,'train_scaled.csv'])

#This refers to the randomly sampled test set, sampled from the data shared in confidence with the University of Vienna 
# (but, this is not relevant to the time-split evaluation):
#prep_rand_test_csv = os.path.sep.join([vienna_train_val_test_files_local_folder,'test_scaled.csv'])

#This refers to the time-split test set which was never shared with the University of Vienna:
raw_ext_test_csv = os.path.sep.join([prep_vienna_soil_ext_data_local_folder,'results_only_csns_plus_smiles_inchis_no_old_cmpds_no_old_studies.csv'])


logging.debug(f'vienna_train_val_test_files_local_folder={vienna_train_val_test_files_local_folder}')
logging.debug(f'prep_vienna_soil_ext_data_local_folder={prep_vienna_soil_ext_data_local_folder}')

def report_contents_of_directory_subdirs(top_dir,top_dir_name='checkpoint directory'):

    logging.info('*'*10)
    logging.info(f'Contents of {top_dir_name} = {top_dir}')



    with os.scandir(top_dir) as scandir_obj:
        subdirs = [os.path.sep.join([top_dir,obj.name]) for obj in scandir_obj if obj.is_dir()]

        for sub_dir in subdirs:
            logging.info('='*10)
            logging.info(f'sub-directory = {sub_dir}')
            logging.info(f'sub-directory contents:')
            for file_name in glob.glob(os.path.sep.join([sub_dir,'*'])):
                relative_file_name = os.path.basename(file_name)
                logging.info(relative_file_name)
            logging.info('='*10)
    
    logging.info('*'*10)

        

def run_cmd_and_log_outputs(cmd):
    #https://docs.python.org/3/library/subprocess.html
    subprocess_completed_process_obj = subprocess.run(cmd,capture_output=True,shell=True,text=True)

    logging.info(f'{cmd} stdout: {subprocess_completed_process_obj.stdout}')
    logging.debug(f'{cmd} stderr: {subprocess_completed_process_obj.stderr}')

    subprocess_completed_process_obj.check_returncode()

def prepare_raw_test_set_file(test_file):
    logging.info(f'Using prepare_csv, to normalize metadata features consistently to training set scaling, prior to generating predictions on the test set in this file: {test_file}! \n See output below for options!')

    prep_test_file = re.sub('(\.csv$)','_prepared.csv',test_file)
    assert not prep_test_file == test_file,test_file
    
    cmd = f'prepare_csv --train "{raw_train_csv}" --query "{test_file}" --out "{prep_test_file}"'

    run_cmd_and_log_outputs(cmd)

    return prep_test_file

def get_full_name_of_model_checkpoint_file(checkpoints_top_dir,model_type_str,type_of_kinetics,integer_indicating_metadata_combination_to_use):

    if model_type_str in ['tc','param']:
        checkpoints_subdir = f'{type_of_kinetics}_{model_type_str}'
        checkpoint_prefix = checkpoints_subdir
    else:
        raise Exception(f'Unexpected model_type_str={model_type_str}')
        
    metadata_combination_list = list(get_meta_data_dict().values())[integer_indicating_metadata_combination_to_use]

    if [] == metadata_combination_list:
        checkpoint_suffix = 'no_meta.ckpt'
    else:
       checkpoint_suffix = f"{'-'.join(metadata_combination_list)}.ckpt"
    
    full_name_of_model_checkpoint_file = os.path.sep.join([checkpoints_top_dir,checkpoints_subdir,f'{checkpoint_prefix}_{checkpoint_suffix}'])


    return full_name_of_model_checkpoint_file

def get_pred_ready_test_file_when_c0_is_determined_from_observed_t0_recovery(pred_ready_test_file):

    _pred_ready_test_file = re.sub('(\.csv$)','_experi_c0.csv',pred_ready_test_file)
    assert not _pred_ready_test_file == pred_ready_test_file,pred_ready_test_file

    df = pd.read_csv(pred_ready_test_file)

    df_c0 = calc_c0(df=df).rename({"c0_mean": "c0"}, axis=1)
    
    df_c0.to_csv(_pred_ready_test_file,index=False)


    return _pred_ready_test_file


def compute_predictions(pred_ready_test_file,prep_train_file,model_type_str,type_of_kinetics,checkpoints_top_dir,integer_indicating_metadata_combination_to_use,predefined_c0=None):
    
    predictions_file = re.sub('(\.csv$)',f'_m.type={model_type_str}_{type_of_kinetics}_metadata_opt={integer_indicating_metadata_combination_to_use}_c0={predefined_c0}.csv',pred_ready_test_file)
    assert not predictions_file == pred_ready_test_file,pred_ready_test_file

    full_name_of_model_checkpoint_file = get_full_name_of_model_checkpoint_file(checkpoints_top_dir,model_type_str,type_of_kinetics,integer_indicating_metadata_combination_to_use)

    if full_name_of_model_checkpoint_file is None:
        return None

    if not Path(full_name_of_model_checkpoint_file).exists():
        logging.info(f'This model checkpoint does not exist: {full_name_of_model_checkpoint_file}')
        return 1
    
    if not predefined_c0 is None:
        _pred_ready_test_file = pred_ready_test_file
    else:
        _pred_ready_test_file = get_pred_ready_test_file_when_c0_is_determined_from_observed_t0_recovery(pred_ready_test_file)

    logging.info(f'Applying kin_predict, with predefined_c0 = {predefined_c0} to os.path.basename(_pred_ready_test_file)= {os.path.basename(_pred_ready_test_file)}, with checkpoint file = {full_name_of_model_checkpoint_file}')
    
    cmd = f'kin_predict --model "{model_type_str}" --ckpt "{full_name_of_model_checkpoint_file}" --data "{_pred_ready_test_file}" --out "{predictions_file}" --metadata {integer_indicating_metadata_combination_to_use} --applicability "{prep_train_file}"'

    if not predefined_c0 is None:
        cmd += f' --c0 {predefined_c0}'
    
    run_cmd_and_log_outputs(cmd)

def get_eval_ready_test_file(pred_ready_test_file,type_of_kinetics_considered='sfo'):

    _type_of_kinetics_considered = type_of_kinetics_considered.upper()

    eval_ready_test_file = re.sub('(\.csv)',f'_exp_{_type_of_kinetics_considered}_dt50.csv',pred_ready_test_file)
    assert not eval_ready_test_file == pred_ready_test_file

    cmd = f'fit_params --system {_type_of_kinetics_considered} --data "{pred_ready_test_file}" --out "{eval_ready_test_file}"'

    run_cmd_and_log_outputs(cmd)

    return eval_ready_test_file

def evaluate_predictions(eval_ready_test_file_sfo,eval_ready_test_file_dfop,eval_ready_test_file_sforb,prep_train_file,checkpoints_top_dir,datamodules_top_dir,predefined_c0=None):

    logging.info(f'Applying evaluate_models_on_new_data to all these files = {",".join([os.path.basename(f) for f in [eval_ready_test_file_sfo,eval_ready_test_file_dfop,eval_ready_test_file_sforb]])} \n See output below for options!')
      
    eval_report_dir = re.sub('(\.csv$)',f'_EVAL_c0={predefined_c0}',eval_ready_test_file_sfo.replace('_exp_SFO_dt50','_SFO_DFOP_SFORB_DT50'))
    assert not eval_report_dir == eval_ready_test_file_sfo,eval_ready_test_file_sfo
    assert not eval_report_dir == eval_ready_test_file_dfop,eval_ready_test_file_dfop
    assert not eval_report_dir == eval_ready_test_file_sforb,eval_ready_test_file_sforb

    dir_to_model_checkpoint = checkpoints_top_dir

    cmd = f'evaluate_models_on_new_data --dm "{datamodules_top_dir}" --data_sfo "{eval_ready_test_file_sfo}" --data_dfop "{eval_ready_test_file_dfop}" --data_sforb "{eval_ready_test_file_sforb}" --out "{eval_report_dir}" --applicability "{prep_train_file}" --ckpts "{dir_to_model_checkpoint}"'

    if not predefined_c0 is None:
        cmd += f' --c0 {predefined_c0}'
    
    run_cmd_and_log_outputs(cmd)

def create_empty_dir_or_replace_if_it_exists(dir_name,retry=0,max_retries=1):
    try:
        os.mkdir(dir_name)
        logging.info(f'Created this empty directory : {dir_name}')
    except Exception as err:
        logging.info(f'directory {dir_name} already exists!')
        
        rmtree(dir_name, ignore_errors=True)

        time.sleep(5)

        if not Path(dir_name).exists():
            logging.info(f'Removed directory {dir_name} prior to creating it!')
        else:
            retry += 1
               
            if retry < max_retries:

                logging.info(f'Failed to remove directory {dir_name}. Calling this function again for retry attempt no. {retry}')
                

                create_empty_dir_or_replace_if_it_exists(dir_name,retry=retry)
            else:
                raise Exception(f'Maximum retries (= {max_retries}) reached without success! \n You will need to delete {dir_name} manually and re-run this script!')

def correct_non_numeric_moisture_value(df):
    df_train = df

    #copied from src/kin/_prepare_csv.py

    # insert 100 for flooded
    mask = df_train["moisture"] == "flooded soil"
    df_train.loc[mask, "moisture"] = 100
    df_train.moisture = df_train.moisture.astype(int)

    return df_train

def get_soil_name_to_other_metadata_values_derived_from_training_set(raw_train_csv,soil_name_field):

    df = pd.read_csv(raw_train_csv)

    df = correct_non_numeric_moisture_value(df)

    soil_name_to_other_metadata_values_derived_from_training_set = defaultdict(dict)

    

    #Based upon fields highlighted as potentially relevant during model development by University of Vienna:
    other_relevant_metadata_fields = ['soil','om', 'cec', 'ph_cacl2', 'moisture', 'sand', 'silt', 'clay', 'soil_classification']

    #==============================
    #Sanity check
    assert soil_name_field == other_relevant_metadata_fields[0],f'other_relevant_metadata_fields[0]={other_relevant_metadata_fields[0]} vs. soil_name_field={soil_name_field}'
    #===============================

    dict_of_summary_stats_functions_for_other_relevant_metadata_fields = dict(zip(other_relevant_metadata_fields,[pd.Series.mode]+[pd.Series.median]*7 + [pd.Series.mode]))

    for other_field in other_relevant_metadata_fields:
        if not soil_name_field == other_field:
            soil_name_to_other_field_summary_vals = get_per_x_field_rep_stats_for_y_field_vals(df,x_field=soil_name_field,y_field=other_field,y_field_opts_to_rep_stat_funct_dict=dict_of_summary_stats_functions_for_other_relevant_metadata_fields)
        else:
            soil_name_to_other_field_summary_vals = dict(zip(df[soil_name_field].tolist(),df[soil_name_field].tolist()))


        for soil_name in soil_name_to_other_field_summary_vals:
            soil_name_to_other_metadata_values_derived_from_training_set[soil_name][other_field] = soil_name_to_other_field_summary_vals[soil_name]

    return soil_name_to_other_metadata_values_derived_from_training_set

def replace_exp_with_train_set_derived_soil_metadata(row,soil_name_field,soil_name_to_other_metadata_values_derived_from_training_set):

    row_soil_name = row[soil_name_field]

    for other_metadata_name in soil_name_to_other_metadata_values_derived_from_training_set[row_soil_name].keys():

        train_set_derived_val = soil_name_to_other_metadata_values_derived_from_training_set[row_soil_name][other_metadata_name]

        #==============================
        #Sanity check
        if other_metadata_name == soil_name_field:
            assert train_set_derived_val == row_soil_name,f'train_set_derived_val={train_set_derived_val},row_soil_name={row_soil_name}'
        #==============================

        row[other_metadata_name] = train_set_derived_val

    return row


def replace_ext_test_exp_soil_metadata(raw_ext_test_csv,soil_name_field,soil_name_to_other_metadata_values_derived_from_training_set):

    precursor_to_prep_ext_test_csv = re.sub('(\.csv$)','_tr.set.meta.csv',raw_ext_test_csv)
    assert not precursor_to_prep_ext_test_csv == raw_ext_test_csv

    df = pd.read_csv(raw_ext_test_csv)

    df = df.apply(replace_exp_with_train_set_derived_soil_metadata,axis=1,args=(soil_name_field,soil_name_to_other_metadata_values_derived_from_training_set,))

    df.to_csv(precursor_to_prep_ext_test_csv,index=False)

    return precursor_to_prep_ext_test_csv

def replace_experimental_with_training_set_derived_soil_metadata(raw_ext_test_csv,raw_train_csv):

    soil_name_field = 'soil'

    soil_name_to_other_metadata_values_derived_from_training_set = get_soil_name_to_other_metadata_values_derived_from_training_set(raw_train_csv,soil_name_field)

    precursor_to_prep_ext_test_csv = replace_ext_test_exp_soil_metadata(raw_ext_test_csv,soil_name_field,soil_name_to_other_metadata_values_derived_from_training_set)

    return precursor_to_prep_ext_test_csv

def main():
    print('THE START')

    report_contents_of_directory_subdirs(top_dir=checkpoints_top_dir)

    #For predicting the outcome of soil kinetics experiments in advance, as opposed to predicting the outcome of experiments once they have started, neither the experimental c0 nor the experimentally measured - sample specific - soil metadata should be considered
    for use_test_set_exp_metadata in [False,True]:

        if not use_test_set_exp_metadata:
            precursor_to_prep_ext_test_csv = replace_experimental_with_training_set_derived_soil_metadata(raw_ext_test_csv,raw_train_csv)
        else:
            precursor_to_prep_ext_test_csv = raw_ext_test_csv

        #normalize metadata features consistently to training set scaling
        prep_ext_test_csv = prepare_raw_test_set_file(test_file=precursor_to_prep_ext_test_csv)

        #Specify the percentage recovery at time t0. If not specified (predefined_c0=None), then this is computed as the average of the empirically observed measurements at t0
        for predefined_c0 in [100.0,None]:
            assert (isinstance(predefined_c0,float) and predefined_c0 > 70 and predefined_c0 <= 120) or (predefined_c0 is None),predefined_c0

            for pred_ready_test_file in [prep_ext_test_csv]:#,prep_rand_test_csv]:
                
                datamodules_top_dir = os.path.sep.join([top_data_dir,f'{os.path.basename(pred_ready_test_file)}_dm_predef_c0={predefined_c0}'])

                create_empty_dir_or_replace_if_it_exists(dir_name=datamodules_top_dir)
                    

                # prepare_params
                eval_ready_test_file_sfo = get_eval_ready_test_file(pred_ready_test_file,type_of_kinetics_considered="sfo")
                eval_ready_test_file_dfop = get_eval_ready_test_file(pred_ready_test_file,type_of_kinetics_considered="dfop")
                eval_ready_test_file_sforb = get_eval_ready_test_file(pred_ready_test_file,type_of_kinetics_considered="sforb")

                evaluate_predictions(eval_ready_test_file_sfo,eval_ready_test_file_dfop,eval_ready_test_file_sforb,prep_train_file,checkpoints_top_dir,datamodules_top_dir,predefined_c0=predefined_c0)

                ###############################
                #The following illustrates how to apply specific checkpoints of saved models to generate predictions for the test sets.
                #These model checkpoints are invoked during the course of generating the evaluation statistics above.
                #Checks were carried out to confirm the consistency between evaluating the following predictions manually and the automated generation of evaluation statistics carried out in the previous step.
                ################################

                for integer_indicating_metadata_combination_to_use in [0,4,7,10,11,27,28,36]:
                    for model_type_str in ['tc','param']:
                        for type_of_kinetics in ['sfo','dfop','sforb']:

                            pred_opts_str = f'metadata opt = {integer_indicating_metadata_combination_to_use}, model_type_str = {model_type_str}, kinetics = {type_of_kinetics}'

                            try:
                                try:
                                    compute_predictions(pred_ready_test_file,prep_train_file,model_type_str,type_of_kinetics,checkpoints_top_dir,integer_indicating_metadata_combination_to_use,predefined_c0=predefined_c0)
                                except NotImplementedError as imp_err:
                                    logging.debug(f'NotImplementedError caught: {pred_opts_str} : {imp_err}')
                            except CalledProcessError as cmd_err:
                                logging.debug(f'CalledProcessError: {pred_opts_str} : {cmd_err}')


    print('THE END')

    return 0

if __name__ == '__main__':
    logger = logging.getLogger(__name__)
    logging.basicConfig(filename=f'{base_name_this_file}.log', level=DEBUG,filemode='w',force=True)
    sys.exit(main())