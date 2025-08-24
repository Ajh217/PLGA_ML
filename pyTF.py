# Load modules ==============================================================
import math
import matplotlib
matplotlib.use("TkAgg") # plotting on wayland
import matplotlib.pyplot as plt # For plotting
import numpy as np  # number operations
import pandas as pd # For handling data
## 'odfpy' needed to open ODS files
pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
import seaborn as sns # For specialized plotting
import sklearn
# For neural network processing
from sklearn.model_selection import train_test_split # ML op: train test split
from sklearn import preprocessing
from sklearn.feature_selection import VarianceThreshold # zero variance filter
from sklearn.preprocessing import MinMaxScaler # ML op: scale vectors
from sklearn.metrics import mean_squared_error
import tensorflow as tf # TensorFlow for ML/deep learning
import keras
from keras import layers # For building NNets
from keras.utils import plot_model # For plotting NNet structure
# For linear model
from sklearn.linear_model import LinearRegression


# Load data ================================================================= 
df = pd.read_excel("ExperimentPlan.ods")

# Get columns for machine learning
ml_cols = ['perc_L', 'mean_MW_kDa', 'PLGA_DPPC_mol_ratio', 
  'PLGA_PEG_lipid_mol_ratio', 'payload', 'PLGA_payload_mol_ratio',
  'size_nm', 'pdi'] # 'percEE'

# Subset machine learning columns
dfML = df[ml_cols].copy()

# Drop zero variance columns
dfML = dfML.loc[:, dfML.nunique() != 1]

# Define machine learning parameters ========================================
## Training data percent
train_perc = 0.80
test_perc = 1 - train_perc

# Set random state seed
seed = 42

# Max/Min scaler
scaler = MinMaxScaler(feature_range=(0,1))

# Map numerical values to payload 
dfML['payload'] = dfML['payload'].replace({
    'Docetaxel': 0,
    'Docetaxel/F2F-229': 0.5,
    'F2F-229': 1
})

# SPLIT DATA ================================================================
X =  dfML.drop(["size_nm", "pdi"] ,axis= 1)
y_size = dfML['size_nm']
y_pdi = dfML['pdi']

num_rows = len(X)
m_outputs = 1
n_hidden_nodes = int( 2 * np.sqrt((m_outputs+2)*num_rows) )

## Size Model ===============================================================
X_size_train, X_size_test, y_size_train, y_size_test = train_test_split(#
  X, y_size, test_size = test_perc, random_state=seed
)

# Scale the data
X_size_train_scaled = scaler.fit_transform(X_size_train)
X_size_test_scaled = scaler.fit_transform(X_size_test)

# Create data frame with the scaled X values
X_size_train_scaled = pd.DataFrame(data=X_size_train_scaled, columns=X_size_train.columns)
X_size_test_scaled = pd.DataFrame(data=X_size_test_scaled, columns=X_size_test.columns)

# Get number of nodes for input layer
num_inputLayer_size = len(X_size_train_scaled.columns)

# Build a simple neural network
input_size_layer = tf.keras.Input(shape=(num_inputLayer_size,))
dense_size_layer_1 = tf.keras.layers.Dense(units=n_hidden_nodes,
  activation="relu")(input_size_layer)
output_size_layer = tf.keras.layers.Dense(units=1, activation="linear", 
  name="size_output")(dense_size_layer_1)

# Build the model
nn_size_model = tf.keras.Model(inputs=input_size_layer,
 outputs=output_size_layer)

# Compile the model
nn_size_model.compile(loss=tf.keras.losses.mae,
  optimizer=tf.keras.optimizers.SGD(),
  metrics=['mse'])

# Train the model
history_size = nn_size_model.fit(X_size_train_scaled, y_size_train,
  epochs= 200, batch_size = 10, 
  validation_data = (X_size_test_scaled, y_size_test),
  verbose = 1)

# PLot the loss function (size)
fig = plt.figure()
ax = fig.add_subplot(111)
ax.plot(history_size.history['loss'])
plt.ylabel('Loss')
plt.xlabel('Epoch')


# ============================================================================
### Run size model building in a loop to find best hyperparameters
seed_list = [42, 1776, 1926, 1946, 2020] # Random numbers
test_perc_list = [0.30, 0.25, 0.20, 0.15] # % data for _testing_ data
epochs_list = [100, 200, 500, 1000] # number of training epochs
learnRate_list = [0.01, 0.001, 0.0001, 0.00001] # learning rate

# Different potential model optimizers
## https://www.tensorflow.org/api_docs/python/tf/keras/optimizers
## tf.keras.optimizers.Adam()
## tf.keras.optimizers.AdamW()
## tf.keras.optimizers.Lion()
## tf.keras.optimizers.SGD()

# Output file
first_write = False
output_file = 'data/tf_hyperParameter_optimization.csv'

for seed in seed_list:
    for test_perc in test_perc_list:
        for epochs in epochs_list:
            for learnRate in learnRate_list:
                # Get current date/time
                now = datetime.now()
                now_str = now.strftime("%Y-%m-%d %H:%M:%S")
                # Split training/testing data
                X_size_train, X_size_test, y_size_train, y_size_test = train_test_split(X, y_size, test_size = test_perc, random_state=seed)
                # Scale the data
                X_size_train_scaled = scaler.fit_transform(X_size_train)
                X_size_test_scaled = scaler.fit_transform(X_size_test)
                # Create data frame with the scaled X values
                X_size_train_scaled = pd.DataFrame(data=X_size_train_scaled, columns=X_size_train.columns)
                X_size_test_scaled = pd.DataFrame(data=X_size_test_scaled, columns=X_size_test.columns)
                # Get number of nodes for input layer
                num_inputLayer_size = len(X_size_train_scaled.columns)
                # Build a simple neural network
                input_size_layer = tf.keras.Input(shape=(num_inputLayer_size,))
                dense_size_layer_1 = tf.keras.layers.Dense(units=n_hidden_nodes, activation="relu")(input_size_layer)
                output_size_layer = tf.keras.layers.Dense(units=1, activation="linear", 
                                                          name="size_output")(dense_size_layer_1)
                # Build the model
                nn_size_model = tf.keras.Model(inputs=input_size_layer, outputs=output_size_layer)
                # Compile the model
                nn_size_model.compile(loss=tf.keras.losses.mae,
                                      optimizer=tf.keras.optimizers.Adam(learning_rate=learnRate),
                                      metrics=['mse'])
                # Train the model
                history_size = nn_size_model.fit(X_size_train_scaled, y_size_train, 
                                                 epochs= epochs, batch_size = 10, 
                                                 validation_data = (X_size_test_scaled, y_size_test), verbose = 1)
                # Make prediction on testing data
                y_size_predict = nn_size_model.predict(X_size_test_scaled)
                mse_size = mean_squared_error(y_size_test, y_size_predict)
                rmse_size = np.sqrt(mse_size)
                temp_df = pd.DataFrame({'logtime': [now_str], 'seed':[seed], 'epochs':[epochs], 'test_perc':[test_perc], 'learn_rate':[learnRate], 'rmse':[rmse_size]})
                temp_df.to_csv(output_file, mode='a', header=first_write, index=False)
