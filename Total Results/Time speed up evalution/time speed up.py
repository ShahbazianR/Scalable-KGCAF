import pandas as pd

def create_runtime_table(csv_file, mode, output_file):
    """
    Processes a CSV of algorithm runs and creates a table of run times per instance and algorithm.

    Parameters:
    - csv_file: str, path to the input CSV file
    - mode: str, 'sequential' or 'parallel'
    - output_file: str, path to save the output CSV file
    """
    # Load the CSV
    df = pd.read_csv(csv_file)
    
    # Filter by mode
    df = df[df['mode'] == mode]
    
    # Compute average runtime across seeds for each depot
    avg_seed_runtime = df.groupby(['instance_id', 'algorithm', 'depot_id'])['run_time_s'].mean().reset_index()

    print(avg_seed_runtime)
    
    # Aggregate per instance based on mode
    if mode == 'parallel':
        # Max of depot averages
        instance_runtime = avg_seed_runtime.groupby(['instance_id', 'algorithm'])['run_time_s'].max().reset_index()
    elif mode == 'sequential':
        # Sum of depot averages
        instance_runtime = avg_seed_runtime.groupby(['instance_id', 'algorithm'])['run_time_s'].sum().reset_index()
    else:
        raise ValueError("Mode must be either 'sequential' or 'parallel'")
    
    # Pivot to have instances as rows and algorithms as columns
    runtime_table = instance_runtime.pivot(index='instance_id', columns='algorithm', values='run_time_s')
    
    # Save to CSV
    runtime_table.to_csv(output_file)
    
    return runtime_table

# Example usage
parallel_csv_file = 'vrp_experiment_results_Vidal_a_parallel only.csv'
sequential_csv_file = 'vrp_experiment_results_Vidal_a_sequential.csv'
output_file_parallel = 'runtime_table_parallel.csv'
output_file_sequential = 'runtime_table_sequential.csv'

# For parallel mode
df_parallel = create_runtime_table(parallel_csv_file, 'parallel', output_file_parallel)

# For sequential mode
df_sequential = create_runtime_table(sequential_csv_file, 'sequential', output_file_sequential)

print("Tables created and saved successfully!")
