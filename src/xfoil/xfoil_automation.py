import os
import subprocess
import pandas as pd

# Main directory and program settings
base_dir = r"C:\Users\Public\XFOIL_Test"
xfoil_path = "xfoil.exe"  # Ensure XFOIL is in your system PATH, or provide the full path (e.g., r"C:\XFOIL\xfoil.exe")
master_csv_path = os.path.join(base_dir, "xfoil_master_dataset.csv")

# Aerodynamic conditions
alpha_start = -12
alpha_end = 12
alpha_step = 1
# Using the exact same 6 Reynolds numbers as your CFD dataset
reynolds_numbers = [500000, 1000000, 1500000, 3000000, 4500000, 6000000] 

all_data = []

print("Starting XFOIL automation...")

# Loop through all folders in the base directory
for folder_name in sorted(os.listdir(base_dir)):
    folder_path = os.path.join(base_dir, folder_name)
    
    # Check if it is a directory and contains "NACA"
    if os.path.isdir(folder_path) and "NACA" in folder_name:
        # Extract the 4 digits from the folder name (e.g., gets "0012" from "003_NACA_0012")
        naca_code = folder_name.split("_")[-1]
        print(f"Processing NACA {naca_code}...")
        
        for re_num in reynolds_numbers:
            polar_file = os.path.join(folder_path, f"polar_Re{re_num}.txt")
            
            # Remove old polar files to avoid appending to outdated data
            if os.path.exists(polar_file):
                os.remove(polar_file)
            
            # Create XFOIL input commands (Graphics disabled)
            xfoil_input = f"""
PLOP
G

NACA {naca_code}
PANE
OPER
Visc {re_num}
ITER 300
PACC
{polar_file}

ASeq {alpha_start} {alpha_end} {alpha_step}
PACC
QUIT
"""
            # Run XFOIL in the background
            process = subprocess.Popen(xfoil_path, stdin=subprocess.PIPE, 
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            process.communicate(xfoil_input)
            
            # Parse the generated txt polar file
            if os.path.exists(polar_file):
                with open(polar_file, 'r') as f:
                    lines = f.readlines()
                
                start_idx = 0
                # Find the line where the data numbers actually start (skipping the text header)
                for i, line in enumerate(lines):
                    if "alpha" in line.lower() and "cl" in line.lower():
                        start_idx = i + 2
                        break
                        
                for line in lines[start_idx:]:
                    parts = line.split()
                    if len(parts) >= 7:
                        # Map to strictly lowercase variables (case-sensitive requirement)
                        alpha_val = float(parts[0])
                        cl_val = float(parts[1])
                        cd_val = float(parts[2])
                        cm_val = float(parts[4])
                        
                        all_data.append({
                            "aerofoil": f"NACA_{naca_code}",
                            "reynolds": re_num,
                            "alpha": alpha_val,
                            "cl": cl_val,
                            "cd": cd_val,
                            "cm": cm_val
                        })

# Convert the list of dictionaries to a pandas DataFrame and save to CSV
df = pd.DataFrame(all_data)
df.to_csv(master_csv_path, index=False)
print(f"\nDone! All data successfully extracted and saved to: {master_csv_path}")
