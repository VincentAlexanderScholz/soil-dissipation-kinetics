# Modelling the Dissipation Kinetics of Small Molecules in Soil

This code repo presents the code used to build, apply and evaluate models for the dissipation kinetics of small molecules in soil developed in the context of a University of Vienna collaboration with Syngenta.

Please see the Open Source license file for details of the terms under which you can use this code.

This README is organised into the following sections:

[1] Setup. This describes how to install this code - required for defining the commands referred to below - and its dependencies within a conda environment, after cloning this repository from GitHub.

[2] Data Format. This describes the format of the soil dissipation kinetics data, including the data originally split into training, validation and randomly sampled test subsets. This format must be consistent with the format of data used for any subsequent temporal (= time-split) validation.

[3] Preparing Data for Training, Validation, Randomly Sampled Test Data Evaluation. This describes the preparation of the data from the raw files constructed according to the format described in the last section, using the prepare_csv command.

[4] Training. This describes how to build models from the data using the Deep-Learning architecture specific commands: tc_gnn = time-course (tc) graph-neural network (gnn), param_gnn = pre-fitted parameter gnn

[5] Evaluation on the Randomly Sampled Test Set. This describes how to use the evaluate_models command to generate model performance statistics for the randomly sampled test set.

[6] Prediction. This describes how to use the kin_predict command to apply saved models (= checkpoints) to new data, prepared according to the Data Format described above.

[7] Time-Split Evaluation. This describes how to run the script used to apply the models to the time-split test set, after this was prepared according to the Data Format described above, including generation of performance statistics and predictions.

[8] Chemical Space Visualization. This describes how to run the script used to generate the UMAP visualizations of chemical space comparing the different subsets of the Syngenta data set (training, validation, randomly sampled test data, time-split test set) to the chemical space of the PPDB.

[9] Example Jupyter Notebook. This illustrates how the code can be used for model building based on synthetic data corresponding to the required Data Format.

## Setup

This repository was developed on Rocky Linux 9.

Before running the following commands, make sure you have cloned this repository into a local directory called soil-time-course.

Run the following snippet in your terminal. Substitute `micromamba` with the conda frontend of your choice, e.g. 'conda' if using miniforge.

```bash
micromamba create -n soil_time_course -c conda-forge python=3.10.18
micromamba activate soil_time_course
cd soil-time-course
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```
In all cases, calculations were performed whilst the soil_time_course environment was activated.

## Data Format
All commands expect that the data files used for model building and evaluation were created as a single table (for a given subset of the data, e.g. training set) according to the Data Format corresponding to the output of applying the code in the soil-data-extraction repository to raw data files held by Syngenta. This soil-data-extraction code has not been made publicly available, nor have any of the Syngenta data. The following description of the Data Format serves to allow readers to understand how these data were prepared and how they might prepare their own data for modelling using the code in the current repository.


primary_id = ID for a set of soil dissipation time-course data corresponding to a given combination of id_exp - csn - soil [not parsed in the current repository]

id_exp = study identifier [not parsed in the current repository]

csn = unique compound ID

id_compound_raw = a modified version of csn [not parsed in the current repository]

sheet = the sheet number in the raw data Excel workbook from which the data were extracted [not parsed in the current repository]

soil = the name of the soil, e.g. the location from which the soil was sampled

t = time since t0, the start of the experiment

percent_recovery = percentage of the compound concentration, relative to the concentration initially applied to the soil, detected when sampling from the soil at timepoint 't'. Note: importantly, percent_recovery at t0 ( = c0) could be less than or greater than 100%, reflecting random variability or analytical issues.

cassette = the number of the casette

c_unit = unit for c_raw [not parsed in the current repository]

c_raw = the concentration detected when sampling from the soil at timepoint 't' [not parsed in the current repository]

c_corrected_g_ml = c_raw converted to units of g/ml [not parsed in the current repository]

book_ref = a reference for the study conditions [not parsed in the current repository]

soil_classification = a qualitative description of the soil composition, e.g. sandy_clay_loam

ph_h2o = pH measured in distilled water

ph_cacl2 = pH measured in a solution of 0.01M CaCl2

om = percentage of organic matter in the soil

cec = Cation Exchange capacity of the soil in units of meq/ 100g

sand = percentage of sand identified by particle size analysis

silt = percentage of silt identified by particle size analysis

clay = percentage of clay identified by particle size analysis

moisture = percentage of moisture in the soil

Furthermore, the commands expect the existance of a column called `smiles`, which is not an output of the soil-data-extraction pipeline. The models were trained using canonical smiles, and do not consider stereochemistry. There is no salt filter used, since the training and randomly sampled testing data did not include any salts. It is decision of the user whether to use the molecules as a salt or not.

InChIs (in the column `inchi`) and stereo-chemistry independent InChIs (in the column `inchi_non_stereo`) columns were also added using the RDKit, as can be seen in the code. 

## Preparing Data for Training, Validation, Randomly Sampled Test Data Evaluation

For the manuscript we standardized some metadata features to a mean of 0 and a variance of 1. You can replicate this using the `prepare_csv` command.

If you want to train models (including hyperparameter optimization) setup a directory that includes time course training, validation and test data as csv files.

```
/data_directory
|---train.csv
|---val.csv
|---test.csv
```

Technically, the training does not need a `test.csv` in the directory. However, the `evaluate_models` model command does.

## Training

To start a full hyperparameter search with an constrained time series approach use:
```bash
tc_gnn --system SFO --dm /path/to/dir/for/datamodules --data /path/to/raw/data --exp /path/to/dir/for/results --n_trials 100 --n_epochs 1000
```
You can use
```bash
tc_gnn --help
```
to list all options and flags.

Hyperparameters that are optimized are:
- number of convolutions
- number of hidden channels for convolution
- number of units of the linear layers inside GIN-layers.
- number of linear layers of the final MLP
- number of units of linear layers of the final MLP
- activation function
- learning rate
- weight decay

To train gnns based on prefitted parameters (i.e. the parameters of the analytical solutions for the ODEs) use:
```bash
param_gnn --system SFO --dm /path/to/dir/for/datamodules --data /path/to/raw/parameter/data --data_tc /path/to/raw/time_course/data --exp /path/to/dir/for/results --n_trials 100 --n_epochs 1000
```

## Evaluation on the Randomly Sampled Test Set

```bash
evaluate_models --system SFO --model tc --dm /path/to/datamodules --data /path/to/data/test.csv --exp /path/to/results --out /path/for/evaluation_report --applicability /path/to/data/train.csv
```

## Prediction
Use the `kin_predict` command to make predictions. Please note: in case you use weights of models trained for the manuscript, it is necessary to transform the metadata accordingly. Please use the `prepare_csv` command.
```bash
kin_predict --model tc --ckpt /path/to/model.ckpt --data /path/to/data.csv --out /path/to/output/dir --metadata 0
```

The integer behind `--metadata` is linking to a combination of soil features. Use `--help` to show the mapping.

The csv file used as input will be writen unchanged into the output directory, and as a separate file with the predicted recovery. The input csv file needs the following columns:

- "smiles" : containing the smiles of the molecule to predict.
- "c0" : containing the initial recovery at t = 0.
- "t" : all the time containing the time steps you are interested in.
- all the metadata colums you want to use. Use `--help` to select the corresponding set of features.

## Time-Split Evaluation

(i) create the following directories and populate them with these files:

Note: Below, where these directory names are contained inside single quotation marks, this means you can assign names of your own choosing. Otherwise, in the case of the prepared_vienna_soil_ext_data and checkpoints sub-directories, the literal names must be assigned.

'time-split evaluation directory' (e.g. this could have the relative name 'ExternalValidation', with the absolute name referred to by top_data_dir in the scripts)

'vienna_soil_ext_data_local_folder' = 'time-split evaluation directory'/'raw soil data sub-directory'
- Place the raw soil files inside this sub-directory

'time-split evaluation directory'/prepared_vienna_soil_ext_data
- Inside this directory, place the time-split evaluation data set prepared according to the Data Format described above, named results_only_csns_plus_smiles_inchis_no_old_cmpds_no_old_studies.csv

'time-split evaluation directory'/checkpoints
- The saved model files, for the models to be applied to the time-split evaluation test set, should be saved in appropriate sub-directories of this directory: 

- checkpoints/sfo_tc/sfo_tc_cec-ph_cacl2.ckpt

- checkpoints/sfo_tc/sfo_tc_no_meta.ckpt

- checkpoints/sfo_param/sfo_param_om-cec-ph_cacl2-moisture.ckpt

- checkpoints/sfo_param/sfo_param_no_meta.ckpt

- checkpoints/dfop_tc/dfop_tc_om-sand-silt-clay.ckpt

- checkpoints/dfop_tc/dfop_tc_no_meta.ckpt

- checkpoints/dfop_param/dfop_param_om-cec-ph_cacl2-moisture.ckpt

- checkpoints/dfop_param/dfop_param_no_meta.ckpt

- checkpoints/sforb_tc/sforb_tc_ph_cacl2-soil_classification.ckpt

- checkpoints/sforb_tc/sforb_tc_no_meta.ckpt

- checkpoints/sforb_param/sforb_param_om-cec-ph_cacl2-sand-silt-clay.ckpt

- checkpoints/sforb_param/sforb_param_no_meta.ckpt


'time-split evaluation directory'/'data_directory'

Here, 'data_directory' refers to the data_directory sub-folder defined above.

- The raw training set csv, prepared according to Data Format above, and the prepared training, validation and randomly sampled test set CSV files should be placed in this directory, as described above under Preparing Data for Training, Validation, Randomly Sampled Test Data Evaluation

-The prepared versions of these files (prepared using the command prepare_csv) should have the names train_scaled.csv, val_scaled.csv, test_scaled.csv and the raw training set CSV should also be renamed: train_raw.csv





(ii) ensure the following environment variables exist and refer to the locations of the previously created directories:

vienna_soil_ext_data_local_folder = 'vienna_soil_ext_data_local_folder' (defined above)

vienna_train_val_test_files_local_folder = 'time-split evaluation directory'/'data_directory' (defined above)

(iii) run this script (navigate to the directory and type python [name of script]):

scripts/time_split_evaluation/apply_trained_models_to_ext_test_set.py

## Chemical Space Visualization

It is assumed you will run these scripts after the steps described above.

(i) create the following directories and populate them with these files:

Note: Below, where these directory names are contained inside single quotation marks, this means you can assign names of your own choosing.

'ppdb_local_download_dir'
- Place an Excel copy of the PPDB here.

(ii) ensure the following environment variables exist and refer to the locations of the previously created directories:

ppdb_local_download_dir = 'ppdb_local_download_dir'

(iii) run these scripts in the following order (navigate to the directory and type python [name of script]):


scripts/chemical_space_visualisation/extract_ppdb_unique_smiles.py

scripts/chemical_space_visualisation/apply_visualize_chemical_space.py

## Example Jupyter Notebook. 

See the Notebook under \example\

This illustrates how the code can be used for model building based on synthetic data corresponding to the required Data Format.

In order to use this, you will also need to install some optional dependencies and proceed as follows.

Whilst inside the soil_time_course conda environment:

python -m pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install "notebook==7.5.5"

python -m ipykernel install --name soil_time_course --display-name "Python (soil_time_course)"

jupyter notebook

Open the Notebook

Select the Python (soil_time_course) environment as the kernel

Select Kernel -> Restart Kernel and Run All Cells ...

