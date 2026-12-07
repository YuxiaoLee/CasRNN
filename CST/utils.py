import sys, os
import numpy as np, matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from user_setting import *


def delete_files_in_result_folder(cst_file):
    # Split the cst_file string by the dot (.) separator
    split_cst_file = cst_file.split('.')

    # Retrieve the desired portion of the string
    cst_file_main = split_cst_file[0]

    # Build the full path to the Result folder
    result_folder_path = os.path.join(cst_file_main, 'Result')

    # Check if the Result folder exists
    if os.path.exists(result_folder_path):
        # Iterate over the directory tree rooted at result_folder_path
        for root, dirs, files in os.walk(result_folder_path, topdown=False):
            for file_name in files:
                file_path = os.path.join(root, file_name)
                os.remove(file_path)
            for dir_name in dirs:
                dir_path = os.path.join(root, dir_name)
                os.rmdir(dir_path)

        print("All files and subdirectories in the Result folder have been deleted.")
    else:
        print("The Result folder does not exist.")


def save_parameters(fid, parameter_values):
    with open(f'C:/Users/liyux/Cas_RNN/data/{fid}.a', "w") as file:
        for parameter in parameter_values:
            for key, value in parameter.items():
                file.write(f"{key}: {value}\n")


def update_value_in_list_of_dicts(data_list, item_name, new_value):
    for data_dict in data_list:
        if item_name in data_dict:
            data_dict[item_name] = new_value
            # print(f'updated {item_name}={new_value}')
            break


def generate_command(parameter_values):
    num = len(parameter_values)
    # Extract keys and values into separate lists
    names = []
    values = []

    for param in parameter_values:
        for p, v in param.items():
            names.append(str(p))
            values.append(str(v))
    quoted_names = ['"' + item + '"' for item in names]
    quoted_values = ['"' + item + '"' for item in values]

    # VBA code line by line
    line1 = 'Sub Main'
    line2 = f'Dim names(1 To {num}) As String, values (1 To {num}) As String'
    lines = [line1, line2]

    for i in range(num):
        name = quoted_names[i]
        value = quoted_values[i]
        line = f'names({i + 1}) = {name}'
        lines.append(line)
        line = f'values({i + 1}) = {value}'
        lines.append(line)

    last2 = 'StoreParameters(names, values)'
    lines.append(last2)
    last = 'End Sub'
    lines.append(last)

    joined_lines = '\n'.join(lines)

    return joined_lines


def cst_parameter_sweep_and_export(current_project, fid, parameter_values):
    vba_command = generate_command(parameter_values)
    # print(vba_command)
    current_project.schematic.execute_vba_code(vba_command)
    # Run the solver
    current_project.modeler.run_solver()

    for index, treeItem in enumerate(treeItems):
        letter = chr(ord('b') + index)  # Convert index to corresponding letter (b, c, d, ...)
        #export1D(cst_file=cst_file, treeItem=treeItem, data_file=f'C:/Users/liyux/Cas_RNN/data/{fid}.{letter}')
        export1D_time(cst_file=cst_file, treeItem=treeItem, data_file=f'C:/Users/liyux/Cas_RNN/data/{fid}.{letter}')

def export1D_time(cst_file, treeItem, data_file, Real_part_plot=False, Imag_part_plot=False, Magnitude_plot=True):
    # 转换文件路径为绝对路径
    cst_file = os.path.abspath(cst_file)
    data_file = os.path.abspath(data_file)

    # 从 CST 项目中读取数据
    import cst.results as re
    result_file = re.ProjectFile(cst_file, allow_interactive=True)
    result = result_file.get_3d()

    # 获取所有的 1D 结果
    l = result.get_tree_items('0D/1D')

    spara = None  # 初始化变量以保存数据

    # 设定统一的时间轴范围为 0 到 220 ps，采样 2500 个点
    time_min = 0  # 0 ps
    time_max = 60  # 60 ps 转换为秒
    num_points = 2500  # 采样 2500 个点
    unified_time = np.linspace(time_min, time_max, num_points)  # 生成统一的时间轴

    interpolated_data = [unified_time.reshape(-1, 1)]  # 初始化插值后的数据，时间作为第一列

    for i, content in enumerate(l):
        if treeItem in content:
            # 获取端口信号的时间数据和信号值
            item_name = content[content.rfind('\\') + 1:]  # 读取数据的名称
            spara_time = np.array(result.get_result_item(content).get_xdata())  # 获取时间数据
            spara_value = np.array(result.get_result_item(content).get_ydata())  # 获取端口信号的值

            signal_temp = spara_value.reshape(-1, 1)

            # 插值信号到统一的时间轴 (0-220ps, 2500个点)
            signal_temp_interp = np.interp(unified_time, spara_time.flatten(), signal_temp.flatten())
            interpolated_data.append(signal_temp_interp.reshape(-1, 1))  # 添加插值后的数据

            # 绘制插值后的信号
            if Magnitude_plot:
                plt.plot(unified_time, signal_temp_interp, 'r-')  # 将时间轴转换为ps显示
                plt.legend([f'{os.path.basename(data_file)}'], loc='best')
                plt.title(f'{item_name} Time Domain Signal (0-220 ps)')
                plt.xlabel('Time (ps)')
                plt.ylabel('Amplitude')
                plt.savefig(f'C:/Users/liyux/Cas_RNN/data/{os.path.basename(data_file)}.png')
                #plt.show()

    # 将插值后的数据保存为txt文件
    if len(interpolated_data) > 1:
        interpolated_data = np.hstack(interpolated_data)  # 将所有数据组合成一个数组
        headtxt = 'Time(ps)\tAmplitude\n'
        np.savetxt(data_file, interpolated_data, delimiter='\t', header=headtxt, comments='')



def creatresultFolder(dirname):
    # Check whether the specified path exists or not
    isExist = os.path.exists(dirname)
    if not isExist:
        # Create a new directory because it does not exist
        os.makedirs(dirname)
        print("The new directory is created!")


def read_save_parameters():
    from cst import CST
    # Connect to CST Studio Suite
    cst = CST()

    # Open an existing project
    project_file = "./model.cst"
    project = cst.open_project(project_file)

    # Get the current design
    design = project.get_design()

    # Get the parameters of the current design
    parameters = design.get_current_parameters()

    # Iterate over the parameters and print their names and values
    for parameter in parameters:
        name = parameter.get_name()
        value = parameter.get_value()
        print(f"Parameter: {name} = {value}")

    # Disconnect from CST Studio Suite
    cst.disconnect()


if __name__ == "__main__":
    for index, treeItem in enumerate(treeItems):
        letter = chr(ord('b') + index)  # Convert index to corresponding letter (b, c, d, ...)
        fid = 1
        print(f'./data/{fid}.{letter}')

