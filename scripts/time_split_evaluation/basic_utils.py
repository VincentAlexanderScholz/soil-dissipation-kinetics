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
import pandas as pd



def get_per_x_field_rep_stats_for_y_field_vals(df,x_field,y_field,y_field_opts_to_rep_stat_funct_dict):
    ###############################################
    #Based on consulting documentation - 
    #https://pandas.pydata.org/docs/getting_started/intro_tutorials/06_calculate_statistics.html
    #https://pandas.pydata.org/docs/reference/api/pandas.core.groupby.DataFrameGroupBy.agg.html#pandas.core.groupby.DataFrameGroupBy.agg
    #################################################

    rep_stat_func = y_field_opts_to_rep_stat_funct_dict[y_field]

    try:
        res = df[[x_field,y_field]].groupby(x_field).agg(rep_stat_func).to_dict()[y_field]
    except Exception as err:
        print(f'x_field={x_field},y_field={y_field}')
        raise Exception(err)

    return res





