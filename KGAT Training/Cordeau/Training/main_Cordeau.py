from Reading_dataset import *
from scipy.spatial.distance import euclidean
from VNS import *
from tqdm import tqdm
import tensorflow as tf
from time import gmtime, strftime
import copy

from GAT_RL_Model import *
from train_RWDS import train_model

from utils import create_data_on_disk, get_cur_time
import gc

## Cordaeu dataset coordinates are scatterred within a range of -100 to 100 => the max of X and Y is typically around 77-99
## So the coordinates should be first brought to a range of 0-200 and then, 
##   be scaled using division by 200 to be scaled to a range of 0-1 
## The maximum value for the depot coordinates is not close to 100, however, as we scaled the customers, we should follow the same path.
## Maximum Demand value in all dataset instances is 25; So, we can first scale them to 0-10 (as in the random datasets), 
##   and then, divide them by the capacity of the corresponding graph size. Alternatively, we can also scale them by 
##   normalizing the demand values (deviding all by the largest number which is 25) => Whichever gets better results is chosen
## Maximum service time is also 25 in all the instances
## Ready and due time horizons are around 200 to 700; So, we can divide them by 1000, as the due time for depots 
##   are from 0 to 1000, and the max horizon is considered to be 1.

if __name__ == "__main__":
    dataset = "Cordaeu"

    Total_Solution = dict()
    Total_Distances = dict()
    RunTime = dict()

    file_id = list(range(1, 21)) ## 1-21
    routes = {}
    training_times = {}
    
    for dataset_num_ind in tqdm(list(range(len(file_id))), desc=f"Instances: "):
        dataset_num = file_id[dataset_num_ind]
        print(f"\n============ {dataset}_{dataset_num} ============ ")
        if dataset_num <=9:
            data_path = "./Dataset/Public/cordeau2001-mdvrptw/pr0"+str(dataset_num)+".txt"
            ds_title = f"pr0{str(dataset_num)}"
        else:
            data_path = "./Dataset/Public/cordeau2001-mdvrptw/pr"+str(dataset_num)+".txt"
            ds_title = f"{dataset}_pr{str(dataset_num)}"

        routes[ds_title] = []
        data_df, depot_df, Vehicle_info, data_conf = reading_cordeu_ds(data_path)

        # data_df = data_df[0:20]
        # depot_df = depot_df[0:3]

        depot_num = len(depot_df)

        data_df['XCOORD.'] = (data_df["XCOORD."]+100)/200
        data_df['YCOORD.'] = (data_df["YCOORD."]+100)/200
        data_df['DEMAND'] = data_df['DEMAND']/50 #max(data_df['DEMAND'])
        data_df['SERVICE_TIME'] = data_df['SERVICE_TIME']/50
        data_df['READY_TIME'] = data_df['READY_TIME']/1000
        data_df['DUE_DATE'] = data_df['DUE_DATE']/1000

        depot_df['XCOORD.'] = (depot_df["XCOORD."]+100)/200
        depot_df['YCOORD.'] = (depot_df["YCOORD."]+100)/200
        depot_df['DUE_DATE'] = depot_df['DUE_DATE']/1000

        coordinates_customers = dict()
        time_windows_customers = dict()
        demands_customers = dict()
        service_times_customers = dict()
        customers_info = dict()

        coordinates_depots = dict()
        time_windows_depots = dict()

        total_coords = dict()

        index = 0
        for item in range(depot_num):
            coordinates_depots[index] = [depot_df["XCOORD."][item], list(depot_df["YCOORD."])[item]]
            time_windows_depots[index] = [depot_df["READY_TIME"][item], list(depot_df["DUE_DATE"])[item]]

            total_coords[index] = [depot_df["XCOORD."][item], list(depot_df["YCOORD."])[item]]
            index += 1

        for item in list(dict(data_df["XCOORD."]).keys()):
            coordinates_customers[index] = [data_df["XCOORD."][item], list(data_df["YCOORD."])[item]]
            time_windows_customers[index] = [data_df["READY_TIME"][item], list(data_df["DUE_DATE"])[item]]
            demands_customers[index] = list(data_df["DEMAND"])[item]
            service_times_customers[index] = list(data_df["SERVICE_TIME"])[item]

            total_coords[index] = [data_df["XCOORD."][item], list(data_df["YCOORD."])[item]]
            index += 1

        # print("\n ======== Total Coordinates ========")
        # print("Coordinates =>\n", total_coords, '\n')

        # print("\n ======== Depots ========")
        # print("Coordinates =>\n", coordinates_depots, '\n')

        # print("\n ======== Customers ========")
        # print("Coordinates =>\n", coordinates_customers, '\n')


        depots = tf.cast(list(coordinates_depots.values()), tf.float32)
        customers = tf.cast(list(coordinates_customers.values()),  tf.float32)
        demand = tf.cast(list(demands_customers.values()),  tf.float32)
        time_windows = tf.cast(list(time_windows_customers.values()), tf.float32)
        service_times = tf.cast(list(service_times_customers.values()), tf.float32)


        depots = tf.reshape(depots, (1, depots.shape[0], depots.shape[1]))
        customers = tf.reshape(customers, (1, customers.shape[0], customers.shape[1]))
        demand = tf.reshape(demand, (1, demand.shape[0]))
        time_windows = tf.reshape(time_windows, (1, time_windows.shape[0], time_windows.shape[1]))
        service_times = tf.reshape(service_times, (1, service_times.shape[0]))

        # print(depots)
        # print(customers)
        # print(demand)
        # print(time_windows)
        # print(service_times)
        
        cordeau_dataset = tf.data.Dataset.from_tensor_slices((list(depots), list(customers),
                                                       list(demand), list(time_windows),
                                                        list(service_times)))


        save_to_pickle(f'Cordeau_dataset_{ds_title}_{len(data_df)}.pkl', (depots, customers, demand, time_windows, service_times))

        # ########## KGAT Algorithm ########

        del coordinates_customers
        del time_windows_customers
        del demands_customers
        del service_times_customers
        del customers_info

        del coordinates_depots
        del time_windows_depots

        del total_coords

        gc.collect()

        # Parameters of model
        SAMPLES = 1 
        BATCH = 1
        START_EPOCH = 0
        END_EPOCH = 10
        update_target = 2
        FROM_CHECKPOINT = False
        embedding_dim = 32
        LEARNING_RATE = 0.1
        ROLLOUT_SAMPLES = 10 
        NUMBER_OF_WP_EPOCHS = 1
        GRAD_NORM_CLIPPING = 1.0
        BATCH_VERBOSE = 1 
        VAL_BATCH_SIZE = 1 
        SEED = 1234
        GRAPH_SIZE = len(data_df)
        N_Deopts = len(depot_df)
        N_Agents = len(depot_df)
        FILENAME = 'VRP_{}_{}_{}'.format(GRAPH_SIZE, ds_title, strftime("%Y-%m-%d", gmtime()))

        ## Time Window Penalty Coefficients
        ALPHA = 0.1
        BETA = 0.2


        # Initialize model
        model_tf = GAT_RL(embedding_dim, n_agents=N_Agents, n_depots=N_Deopts, n_encode_layers=3, num_heads=8, clip=10., alpha=ALPHA, beta=BETA)
        print(get_cur_time(), 'model initialized')
        
        baseline = copy.deepcopy(model_tf)
        print(get_cur_time(), 'baseline initialized')

        # Training and Validation datasets
        training_dataset = cordeau_dataset
        validation_dataset = cordeau_dataset

        # Initialize optimizer
        optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

        train_model(optimizer,
                model_tf,
                baseline,
                validation_dataset,
                training_dataset,
                batch = BATCH,
                val_batch_size = VAL_BATCH_SIZE,
                start_epoch = START_EPOCH,
                end_epoch = END_EPOCH,
                from_checkpoint = FROM_CHECKPOINT,
                grad_norm_clipping = GRAD_NORM_CLIPPING,
                batch_verbose = BATCH_VERBOSE,
                graph_size = GRAPH_SIZE,
                n_depots= N_Deopts,
                filename = FILENAME,
                update_step = update_target
                )
        del data_df
        del model_tf

        gc.collect()
