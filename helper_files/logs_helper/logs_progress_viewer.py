import pandas as pd
import glob
import os
import re

# 1. Setup Folder and File logic
folder_path = "helper_files/logs_helper/logs"
files = glob.glob(os.path.join(folder_path, "ver_*.csv"))

# Sort files by the number in the filename. 
files.sort(key=lambda x: int(re.findall(r'\d+', x)[0]), reverse=False)


def is_float(val):
    if pd.isna(val): return False
    try:
        float(val)
        return True
    except (ValueError, TypeError):
        return False


baseline_file = files[0]
df_baseline = pd.read_csv(baseline_file)
print(f"Baseline set to: {os.path.basename(baseline_file)}")

# Iterate through all other files
for i in range(1, len(files)):
    current_file = files[i]
    df_current = pd.read_csv(current_file)
    
    output_name = f"compare_vs_oldest_{os.path.basename(current_file)}.xlsx"
    writer = pd.ExcelWriter(output_name, engine='xlsxwriter')

    df_current.fillna('').to_excel(writer, sheet_name='Comparison', index=False)
    
    workbook  = writer.book
    worksheet = writer.sheets['Comparison']
    
    green = workbook.add_format({'bg_color': '#C6EFCE', 'font_color': '#006100'})
    red   = workbook.add_format({'bg_color': '#FFC7CE', 'font_color': '#9C0006'})

    # Loop through the entire dimensions of the current file
    for row in range(len(df_current)):
        for col in range(len(df_current.columns)):
            # Handle potential dimension mismatches between files
            try:
                val_base = df_baseline.iloc[row, col]
                val_curr = df_current.iloc[row, col]

                if pd.isna(val_curr):
                    worksheet.write(row + 1, col, "")
                    continue
                
                if is_float(val_base) and is_float(val_curr):
                    v_base = float(val_base)
                    v_curr = float(val_curr)
                    
                    # +1 on row because Excel headers take up row 0
                    if v_curr > v_base:
                        worksheet.write(row + 1, col, v_curr, green)
                    elif v_curr < v_base:
                        worksheet.write(row + 1, col, v_curr, red)
                    else:
                        worksheet.write(row + 1, col, v_curr)
                else:
                    # Keep strings/non-floats as they are
                    worksheet.write(row + 1, col, val_curr)
            except IndexError:
                # If current file is larger than baseline, write value without color
                val = df_current.iloc[row, col]
                worksheet.write(row + 1, col, df_current.iloc[row, col])

    writer.close()
    print(f"Processed: {os.path.basename(current_file)}")