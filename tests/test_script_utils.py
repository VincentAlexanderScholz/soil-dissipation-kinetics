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
import sys,os
import pandas as pd
from pytest import approx

this_dir = os.path.dirname(os.path.abspath(__file__))
top_code_dir = os.path.dirname(this_dir)
sys.path.append(top_code_dir)

from scripts.time_split_evaluation.basic_utils import get_per_x_field_rep_stats_for_y_field_vals

def test_get_per_x_field_rep_stats_for_y_field_vals():

    df = pd.DataFrame({'a':['x','y','z','y','y'],'b':[1.0,2.0,3.0,2.5,3.0],'c':['L','D','Z','L','D']})

    y_field_opts_to_rep_stat_funct_dict = {'b':pd.Series.median,'c':pd.Series.mode}

    res_dict_b = get_per_x_field_rep_stats_for_y_field_vals(df,x_field='a',y_field='b',y_field_opts_to_rep_stat_funct_dict=y_field_opts_to_rep_stat_funct_dict)

    assert res_dict_b == {'x': 1.0, 'y': 2.5, 'z': 3.0}

    res_dict_c = get_per_x_field_rep_stats_for_y_field_vals(df,x_field='a',y_field='c',y_field_opts_to_rep_stat_funct_dict=y_field_opts_to_rep_stat_funct_dict)

    assert res_dict_c == {'x': 'L', 'y': 'D', 'z': 'Z'}