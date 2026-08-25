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
import pandas as pd
import seaborn as sns
from visualize_chemical_space import get_fp_X_and_ids_df,prepare_X_and_ids_df_for_TSNE,get_tsne_or_umap_plot_of_dataset_with_fp_bit_vector_array_and_subset_labels


vienna_soil_ext_data_local_folder = os.environ['vienna_soil_ext_data_local_folder']

top_data_dir = os.path.dirname(vienna_soil_ext_data_local_folder)

prep_vienna_soil_ext_data_local_folder = os.path.sep.join([top_data_dir,'prepared_vienna_soil_ext_data'])

vienna_train_val_test_files_local_folder = os.environ['vienna_train_val_test_files_local_folder']

prep_train_file = os.path.sep.join([vienna_train_val_test_files_local_folder,'train_scaled.csv'])
prep_val_file = os.path.sep.join([vienna_train_val_test_files_local_folder,'val_scaled.csv'])

#This refers to the randomly sampled test set, sampled from the data shared in confidence with the University of Vienna:
prep_rand_test_csv = os.path.sep.join([vienna_train_val_test_files_local_folder,'test_scaled.csv'])
#This refers to the time-split test set which was never shared with the University of Vienna:
raw_ext_test_csv = os.path.sep.join([prep_vienna_soil_ext_data_local_folder,'results_only_csns_plus_smiles_inchis_no_old_cmpds_no_old_studies.csv'])

#How do these splits compare to the PPDB SMILES?
ppdb_local_download_dir = os.environ['ppdb_local_download_dir']

ppdb_smiles_file = os.path.sep.join([ppdb_local_download_dir,'ppdb_unique_SMILES.csv'])

subset_col = 'Subset'

no_fp_bit_vector_cols = 1024
fp_radius = 3

def get_combined_subsets_df_ready_for_tsne_or_umap(prep_train_file,prep_val_file,prep_rand_test_csv,raw_ext_test_csv,ppdb_smiles_file,subset_col,include_ppdb_smiles=True):

    all_subsets_dfs_read_for_tsne = []

    if not include_ppdb_smiles:
        relevant_csv_subset_files = [prep_train_file,prep_val_file,prep_rand_test_csv,raw_ext_test_csv]
    else:
        relevant_csv_subset_files = [prep_train_file,prep_val_file,prep_rand_test_csv,raw_ext_test_csv,ppdb_smiles_file]

    for csv_file in relevant_csv_subset_files:
        #----------------------
        if csv_file == prep_train_file:
            subset_name = 'Train'
        elif csv_file == prep_val_file:
            subset_name = 'Validation'
        elif csv_file == prep_rand_test_csv:
            subset_name = 'Test (random)'
        elif csv_file == raw_ext_test_csv:
            subset_name = 'Test (time-split)'
        elif csv_file == ppdb_smiles_file:
            subset_name = 'PPDB'
        else:
            raise Exception(f'csv_file={csv_file}')
        #-----------------------
        
        df = pd.read_csv(csv_file)

        df = df.drop_duplicates(subset=['csn'])

        list_of_ids = df['csn'].tolist()
        list_of_smiles = df['smiles'].tolist()

        X_and_ids_df = get_fp_X_and_ids_df(list_of_ids=list_of_ids,list_of_smiles=list_of_smiles,id_col='csn',no_fp_bit_vector_cols=no_fp_bit_vector_cols,fp_radius=fp_radius)

        tsne_ready_df = prepare_X_and_ids_df_for_TSNE(X_and_ids_df=X_and_ids_df,subset_col=subset_col,subset_name=subset_name,id_col='csn',no_fp_bit_vector_cols=no_fp_bit_vector_cols)

        all_subsets_dfs_read_for_tsne.append(tsne_ready_df)
    
    combined_subsets_df_ready_for_tsne = pd.concat(all_subsets_dfs_read_for_tsne).reset_index(inplace=False,drop=True)

    return combined_subsets_df_ready_for_tsne

def main():
    print('THE START')

    subset_names = ['Train','Validation','Test (random)','Test (time-split)','PPDB']
    assert len(subset_names)==len(set(subset_names))
    subset_colour_names = ["blue","black","green","red","purple"]
    assert len(subset_colour_names)==len(set(subset_colour_names))
    assert len(subset_names)==len(subset_colour_names)

    precursor_palette_dict = dict(zip(subset_names,subset_colour_names))
    #change saturation of colours to make them easier to distinguish
    #https://seaborn.pydata.org/generated/seaborn.desaturate.html
    saturation_channel_multiplier_dict = dict(zip(subset_colour_names,[0.6,0.7,0.9,0.9,0.6]))
    palette_dict = {subset_name:sns.desaturate(precursor_palette_dict[subset_name], saturation_channel_multiplier_dict[precursor_palette_dict[subset_name]]) for subset_name in precursor_palette_dict.keys()}

    

    for include_ppdb_smiles in [True,False]:
        combined_subsets_df_ready_for_tsne = get_combined_subsets_df_ready_for_tsne_or_umap(prep_train_file,prep_val_file,prep_rand_test_csv,raw_ext_test_csv,ppdb_smiles_file,subset_col,include_ppdb_smiles=include_ppdb_smiles)

        for tsne_rather_than_umap in [False]:
            for use_pca_first in [False]:
                if tsne_rather_than_umap:
                    plot_prefix_str = f'tsne_include_ppdb={include_ppdb_smiles}_'
                else:
                    plot_prefix_str = f'umap_include_ppdb={include_ppdb_smiles}_'

                for kde in [True]:
                    #kde = True : Kernel Density Estimate plots of the UMAP (or t-SNE) points
                    #see inside def get_tsne_or_umap_plot_of_dataset_with_fp_bit_vector_array_and_subset_labels(...) for details of plotting options

                    if not kde:
                        markers_dict = dict(zip(subset_names,["o","+","x","*","d"]))
                    else:
                        markers_dict = None

                    get_tsne_or_umap_plot_of_dataset_with_fp_bit_vector_array_and_subset_labels(plot_name_prefix=os.path.sep.join([prep_vienna_soil_ext_data_local_folder,plot_prefix_str]),title_prefix=plot_prefix_str,dataset_df=combined_subsets_df_ready_for_tsne,subset_col=subset_col,tsne_rather_than_umap=tsne_rather_than_umap,opaqueness=None,edgecolor=None,use_pca_first=use_pca_first,kde=kde,palette_dict=palette_dict,markers_dict=markers_dict)

    print('THE END')

    return 0

if __name__ == '__main__':
    sys.exit(main())

