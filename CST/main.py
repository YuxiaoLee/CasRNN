# Please open user_setting.py to setup CST model file and export items

from utils import *


# IMPORTANT:
# Check and set parameters in user_setting.py before running code below

if __name__ == '__main__':
    if lib_path is None:
        lib_path = "C:\\Program Files (x86)\\CST Studio Suite 2023\\AMD64\\python_cst_libraries"  # using 2023 version CST as default
    print(lib_path)
    sys.path.append(lib_path)

    # creat data folder if not exist
    creatresultFolder('C:/Users/liyux/Cas_RNN/data')
    # check it works
    import cst
    import cst.interface
    import cst.results

    print(cst.__file__)  # should print '<PATH_TO_CST_AMD64>\python_cst_libraries\cst\__init__.py'

    project = cst.interface.DesignEnvironment()
    project.print_version()

    filename = os.path.abspath(cst_file)


    try:
        my_CST = project.get_open_project(filename)  # if already open
    except:
        my_CST = project.open_project(filename)

    # Print Parameters of project
    print('Total parameters:', len(parameter_values))
    for parameter in parameter_values:
        for key, value in parameter.items():
            print(f'{key}={value}')

    # start R, n_host, theta parameter sweep, add more loop as needed.
    # Question: if loop stop unexpectedly during running, how to resume? Solve using i_ResumeID

    i = 0
    #i_ResumeID = 1159  # Set to last success ID to resume job; set to zero or -1 if NOT in resume mode
    i_ResumeID = 14748

    d1_values = np.arange(42, 45.25, 0.25)
    d2_values = np.arange(42, 45.25, 0.25)
    d3_values = np.arange(42, 45.25, 0.25)
    d4_values = np.arange(42, 45.25, 0.25)
    h_values = np.arange(30, 33, 1)

    # 生成所有可能的组合
    all_combinations = [
        (d1, d2, d3, d4, h) for d1 in d1_values for d2 in d2_values for d3 in d3_values for d4 in d4_values for h in
        h_values
    ]

    # 只选取前15000组组合
    selected_combinations = all_combinations[0:15000]

    # 遍历前15000组合，更新 parameter_values 中的值
    for combination in selected_combinations:
        d1, d2, d3, d4, h = combination

        update_value_in_list_of_dicts(parameter_values, "d1", d1)
        update_value_in_list_of_dicts(parameter_values, "h1", h)
        update_value_in_list_of_dicts(parameter_values, "d2", d2)
        update_value_in_list_of_dicts(parameter_values, "h2", h)
        update_value_in_list_of_dicts(parameter_values, "d3", d3)
        update_value_in_list_of_dicts(parameter_values, "h3", h)
        update_value_in_list_of_dicts(parameter_values, "d4", d4)
        update_value_in_list_of_dicts(parameter_values, "h4", h)
        i+= 1;fid = f'{i:05d}'
        # Save current parameter set
        print('id=', fid, 'd1=', d1, 'h1=', h, 'd2=', d2, 'h2=', h, 'd3=', d3, 'h3=', h, 'd4=',d4, 'h4=', h)
        save_parameters(fid, parameter_values) if i > i_ResumeID else None
        # Run CST
        if i >= i_ResumeID and i % 10 == 0:
            my_CST.close()
            delete_files_in_result_folder(cst_file)
            my_CST = project.open_project(filename)
        cst_parameter_sweep_and_export(my_CST, fid, parameter_values) if i > i_ResumeID else None

    # close project
    my_CST.close()
    project.close()
