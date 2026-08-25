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
#This file was originally part of code developed in the context of a Syngenta funded collaboration with the University of Sheffield.
#Adaptations carried out for the University of Vienna collaboration included adding UMAP functionality.
#Copyright (c) 2021-2025  Syngenta
#####################################
#This code was inspired by consulting the following sources, but the code was not directly adapted from here:
#https://practicalcheminformatics.blogspot.com/2019/11/visualizing-chemical-space.html
#https://github.com/PatWalters/workshop/blob/master/predictive_models/2_visualizing_chemical_space.ipynb
#https://github.com/rdkit/rdkit-tutorials/blob/master/notebooks/005_Chemical_space_analysis_and_visualization.ipynb
#https://scikit-learn.org/1.0/modules/generated/sklearn.decomposition.PCA.html
#https://scikit-learn.org/1.0/modules/generated/sklearn.manifold.TSNE.html
#https://seaborn.pydata.org/generated/seaborn.scatterplot.html
#https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html#matplotlib.axes.Axes.scatter
#https://seaborn.pydata.org/generated/seaborn.move_legend.html
#https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html#matplotlib.axes.Axes.legend
#####################################
import os,sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

#===========================================
#This would not be needed if this code was moved into src - relative imports could be used:
dir_of_this_file = os.path.dirname(os.path.abspath(__file__))
vienna_soil_time_course_project_local_folder = os.path.dirname(os.path.dirname(dir_of_this_file))
if not os.path.basename(vienna_soil_time_course_project_local_folder) == 'soil-time-course': raise Exception(f'This code will only work if it is located in the scripts/chemical_space_visualisation directory of the soil-time-course repo! \n Currently it is located here: {dir_of_this_file} \n The correspondingly estimated vienna_soil_time_course_project_local_folder = {vienna_soil_time_course_project_local_folder} \n The relative name of the local project folder is: {os.path.basename(vienna_soil_time_course_project_local_folder)}')
sys.path.append(vienna_soil_time_course_project_local_folder)
from src.kin.utils import standardized_mol_from_smiles
#============================================



from rdkit.Chem import rdFingerprintGenerator
def get_fp_X_and_ids_df(list_of_ids: list[str],list_of_smiles: list[str],id_col: str ='ID',no_fp_bit_vector_cols: int =1024,fp_radius: int =3) -> pd.DataFrame:
    #understanding based on consulting this: https://greglandrum.github.io/rdkit-blog/posts/2023-01-18-fingerprint-generator-tutorial.html (03/12/2025) 

    #===================================
    assert isinstance(list_of_ids,list)
    assert isinstance(list_of_smiles,list)
    assert len(list_of_ids) == len(list_of_smiles)
    assert len(list_of_ids)==len(set(list_of_ids))
    #We could legitimately have duplicated SMILES:
    #assert len(list_of_smiles)==len(set(list_of_smiles))
    #===================================

    fp_generator = rdFingerprintGenerator.GetMorganGenerator(fpSize=no_fp_bit_vector_cols,radius=fp_radius)
    
    list_of_all_fps_bit_vectors = []
    corresponding_ids_list = []

    for i in range(len(list_of_ids)):
        id_ = list_of_ids[i]
        smiles = list_of_smiles[i]

        try:
            mol = standardized_mol_from_smiles(smiles)

            fp_bit_vector = fp_generator.GetFingerprintAsNumPy(mol)

            assert isinstance(fp_bit_vector,np.ndarray) and fp_bit_vector.shape[0]==no_fp_bit_vector_cols
        except Exception:
            continue

        list_of_all_fps_bit_vectors.append(fp_bit_vector)
        corresponding_ids_list.append(id_)
    
    df = pd.DataFrame(list_of_all_fps_bit_vectors)

    df.insert(0,id_col,corresponding_ids_list)

    return df


def make_sure_pca_components_not_set_too_high(X,pca_components):
    #understanding of the need for this is based on consulting this: https://stackoverflow.com/questions/51040075/why-sklearn-pca-needs-more-samples-than-new-featuresn-components#:~:text=If%20you%20have%20less%20samples,components%20would%20be%20useless%20noise. (21/07/25)
    max_no_pca_components_which_do_not_capture_noise = min(X.shape[0],X.shape[1])

    if pca_components > max_no_pca_components_which_do_not_capture_noise:
        return max_no_pca_components_which_do_not_capture_noise
    else:
        return pca_components

def get_tsne_coords_from_fp_bit_vector_array(fp_bit_vector_array,use_pca_first=True,pca_components=200,tsne_components=2,tsne_perplexity=30.0,tsne_max_iter=1000,tsne_method='barnes_hut',tsne_metric="jaccard",learning_rate=200.0,rand_state=42,tsne_theta=0.0):
    

    #---------------------
    assert isinstance(fp_bit_vector_array,np.ndarray),type(fp_bit_vector_array)
    #--------------------

    X = fp_bit_vector_array

    if use_pca_first:
        _tsne_metric = "euclidean"

        _pca_components_to_use = make_sure_pca_components_not_set_too_high(X=X,pca_components=pca_components)

        pca_transformer = PCA(n_components=_pca_components_to_use,random_state=rand_state)

        X_ready_for_tsne = pca_transformer.fit_transform(X)

        percentage_of_var_in_pca_components = round(100*sum(pca_transformer.explained_variance_ratio_.tolist()),2)
    else:
        _tsne_metric = tsne_metric

        X_ready_for_tsne = X

        percentage_of_var_in_pca_components = None
    
    tsne_transformer = TSNE(n_components=tsne_components,max_iter=tsne_max_iter,method=tsne_method,perplexity=tsne_perplexity,metric=_tsne_metric,learning_rate=learning_rate,random_state=rand_state,angle=tsne_theta)

    X_tsne_coords = tsne_transformer.fit_transform(X_ready_for_tsne)

    return X_tsne_coords,percentage_of_var_in_pca_components

def get_umap_coords_from_fp_bit_vector_array(fp_bit_vector_array,use_pca_first=True,pca_components=200,umap_metric="jaccard", umap_n_neighbors= 100,umap_min_dist=0.1,umap_n_components=2,random_state=42):

    #UMAP options taken from Table 5 and Table S4 of Fooladi et al. (https://pubs.acs.org/doi/10.1021/acs.jcim.5c00475)

    #---------------------
    assert isinstance(fp_bit_vector_array,np.ndarray),type(fp_bit_vector_array)
    #--------------------

    X = fp_bit_vector_array
    
    if use_pca_first:
        _umap_metric = "euclidean"

        _pca_components_to_use = make_sure_pca_components_not_set_too_high(X=X,pca_components=pca_components)

        pca_transformer = PCA(n_components=_pca_components_to_use,random_state=random_state)

        X_ready_for_umap = pca_transformer.fit_transform(X)

        percentage_of_var_in_pca_components = round(100*sum(pca_transformer.explained_variance_ratio_.tolist()),2)
    else:

        _umap_metric = umap_metric

        X_ready_for_umap = X

        percentage_of_var_in_pca_components = None
    
    umap_transformer = UMAP(n_components=umap_n_components,n_neighbors=umap_n_neighbors,min_dist=umap_min_dist,metric=_umap_metric,random_state=random_state)

    X_umap_coords = umap_transformer.fit_transform(X_ready_for_umap)

    return X_umap_coords,percentage_of_var_in_pca_components


def add_tsne_or_umap_coords_to_dataset_with_fp_bit_vector_array_and_subset_labels(dataset_df,subset_col,tsne_rather_than_umap=True,use_pca_first=True):    
    #--------------------------
    assert isinstance(dataset_df,pd.DataFrame),type(dataset_df)
    assert dataset_df.index.tolist() == list(range(dataset_df.shape[0]))
    #--------------------------

    if tsne_rather_than_umap:
        coords_column_names = ['TSNE1','TSNE2']
    else:
        coords_column_names = ['UMAP1','UMAP2']
    

    fp_bit_vector_array = np.array(dataset_df.drop([subset_col],axis=1))

    assert fp_bit_vector_array.shape[0] == dataset_df.shape[0]
    assert fp_bit_vector_array.shape[1] == (dataset_df.shape[1]-1)


    if tsne_rather_than_umap:
        X_coords,percentage_of_var_in_pca_components = get_tsne_coords_from_fp_bit_vector_array(fp_bit_vector_array,use_pca_first=use_pca_first)
    else:
        X_coords,percentage_of_var_in_pca_components = get_umap_coords_from_fp_bit_vector_array(fp_bit_vector_array,use_pca_first=use_pca_first)


    df_with_coords = pd.DataFrame(X_coords)

    #------------------------
    assert len(coords_column_names) == df_with_coords.shape[1]
    assert df_with_coords.shape[1] == X_coords.shape[1]
    #------------------------

    df_with_coords.columns = coords_column_names

    #--------------------------
    assert df_with_coords.index.tolist() == dataset_df.index.tolist()
    #--------------------------

    df_with_coords.insert(0,subset_col,dataset_df[subset_col])

    return df_with_coords,percentage_of_var_in_pca_components,coords_column_names

def get_tsne_or_umap_plot_of_dataset_with_fp_bit_vector_array_and_subset_labels(plot_name_prefix,title_prefix,dataset_df,subset_col,tsne_rather_than_umap=True,opaqueness=None,edgecolor=None,use_pca_first=True,resolution_dpi=600,size_of_marker=12,legend_opaqueness_for_scatter_plot=0.70,kde=False,palette_dict=None,markers_dict=None):

    if palette_dict is None:
        raise Exception('You must provide an explicit dictionary mapping subset names to plot colours!')
    
    if not kde and markers_dict is None:
        raise Exception('You must provide an explicit dictionary mapping subset names to marker symbols!')

    if tsne_rather_than_umap:
        assert 'tsne' in plot_name_prefix and not 'umap' in plot_name_prefix,plot_name_prefix
    else:
        assert not 'tsne' in plot_name_prefix and 'umap' in plot_name_prefix,plot_name_prefix
    
    df_with_coords,percentage_of_var_in_pca_components,coords_column_names = add_tsne_or_umap_coords_to_dataset_with_fp_bit_vector_array_and_subset_labels(dataset_df,subset_col,tsne_rather_than_umap=tsne_rather_than_umap,use_pca_first=use_pca_first)

    sns.set("paper", font_scale=0.9)

    if edgecolor is None:
        lw = 0
    else:
        lw = 1

    if opaqueness is None:
        if not kde:
            #allow overlapping scatter points to be seen
            _opaqueness = 0.20
        else:
            _opaqueness = 0.80
    else:
        _opaqueness = opaqueness

    if not kde:
        #https://seaborn.pydata.org/generated/seaborn.scatterplot.html
        plotting_function = sns.scatterplot
        plot_keyword_arguments_dict = {'alpha':_opaqueness,'edgecolors':edgecolor,'linewidth':lw,'s':size_of_marker,'markers':markers_dict}
        _transparent = True
        _legend_opaqueness = legend_opaqueness_for_scatter_plot
    else:
        #https://seaborn.pydata.org/generated/seaborn.kdeplot.html
        plotting_function = sns.kdeplot
        plot_keyword_arguments_dict = {'alpha':_opaqueness,'fill':False,'common_norm':True,'levels':7,'thresh':0.05}
        _transparent = True
        _legend_opaqueness = _opaqueness

    
    
    matplot_lib_axes_obj = plotting_function(data=df_with_coords,x=coords_column_names[0], y=coords_column_names[1], hue=subset_col,palette=palette_dict,**plot_keyword_arguments_dict)

    

    
    if percentage_of_var_in_pca_components is None:
        title = title_prefix
    else:
        title = f'{title_prefix} - PCA pre-processing captures {percentage_of_var_in_pca_components}% of structural variance'
    
    #plt.title(title)

    sns.move_legend(bbox_to_anchor=(0.5, 1),obj=matplot_lib_axes_obj,loc='lower center',ncol=len(df_with_coords[subset_col].unique().tolist()),frameon=False,title=title,fontsize='medium')

    for legend_handle in matplot_lib_axes_obj.get_legend().legend_handles:
        legend_handle.set_alpha(_legend_opaqueness)


    plt.tight_layout()
    
    if not percentage_of_var_in_pca_components is None:
        plot_name = f'{plot_name_prefix}_after_PCA_kde={kde}.tiff'
    else:
        plot_name = f'{plot_name_prefix}_NOT_after_PCA_kde={kde}.tiff'
    
    

    plt.savefig(plot_name, transparent=_transparent, dpi=resolution_dpi)
    plt.close('all')
    plt.clf()

def prepare_X_and_ids_df_for_TSNE(X_and_ids_df,subset_col,subset_name,id_col,no_fp_bit_vector_cols=1024):

    dataset_df_ready_for_tsne_precursor = X_and_ids_df.drop([id_col],axis=1)

    #-----------------------------
    assert dataset_df_ready_for_tsne_precursor.shape[1] == no_fp_bit_vector_cols
    #-----------------------------

    dataset_df_ready_for_tsne_precursor.insert(0,subset_col,[subset_name]*X_and_ids_df.shape[0])

    dataset_df_ready_for_tsne = dataset_df_ready_for_tsne_precursor

    return dataset_df_ready_for_tsne