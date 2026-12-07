# Global setting for project
# import this file into your code: from user_setting import *

# CST python interfact location and cst model filename
lib_path = "C:\Program Files (x86)\CST Studio Suite 2023\AMD64\python_cst_libraries"  # cst library location on your computer
cst_file = 'C:/Users/liyux/metasurface.cst'     # CST model file, version need match CST software version


# Default CST parameter tables. ALL STRING FORMAT
parameter_values = [
    {"p": 217},
    {"z": 10},
    {"d1": 44.5},
    {"h1": 30},
    {"d2": 44.5},
    {"h2": 30},
    {"d3": 44.5},
    {"h3": 30},
    {"d4": 44.5},
    {"h4": 30}
]


# Item in CST to be exported, can use list to define multple items, first item export as .b, second .c, etc.
treeItems = ['1D Results\Port signals\o2(1),1(1)']
xaxis = 'time/ps'            # plot x-axis
yaxis = 'W^(1/2) '                 # plot y-axis




