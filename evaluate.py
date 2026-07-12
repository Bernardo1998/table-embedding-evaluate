import pandas as pd
import numpy as np
from utils import eval_tables
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
import sklearn.preprocessing

# Required packages:
# pip install scikit-learn pandas numpy scipy xgboost torch

# ============================================================================
# COPIED PREPROCESSING CLASSES FROM process_GQ.py
# ============================================================================

class StandardScaler(object):
    def __init__(self):
        self.loc = None
        self.scale = None

    def fit(self, x):
        self.normalizer = sklearn.preprocessing.QuantileTransformer(
            output_distribution='normal',
            n_quantiles=max(min(x.shape[0] // 30, 1000), 10),
            subsample=int(1e9),
            random_state=0,
        )
        return self

    def transform(self, x):
        Quantized = self.normalizer.fit_transform(x.to_numpy().reshape(-1, 1))
        imputed = np.nan_to_num(Quantized)
        return imputed

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def fit_invert(self, x, encoded_col):
        self.fit_transform(x)
        return self.normalizer.inverse_transform(encoded_col.to_numpy().reshape(-1,1))

class LabelEncoder(object):
    def __init__(self):
        self.mapping = dict()

    def __len__(self):
        return len(self.mapping)

    def fit(self, x):
        self.mapping = {v: i for i, v in enumerate(set(x))}
        return self

    def fit_bin_int(self, x):
        self.bin_int_encoder = x
        return self

    def fit_transform(self, x):
        return np.array(list(map(self.mapping.__getitem__, x)))

    def fit_int_transform(self, x):
        return np.array(x)

    def fit_invert(self, x, encoded_col):
        self.mapping = {v: i for i, v in enumerate(set(x))}
        inverse_mapping = {v: k for k, v in self.mapping.items()}
        return np.array(list(inverse_mapping[i] for i in encoded_col))

class FreqLabelEncoder(object):
    ''' A composition of label encoding and frequency encoding. Not reversible. '''
    def __init__(self):
        self.freq_counts = None

    def __len__(self):
        return len(self.lbl_encoder)

    def fit(self, x):
        self.freq_counts = Counter(x)
        self.lbl_encoder = LabelEncoder().fit(self.freq_counts.values())
        return self

    def transform(self, x):
        freq_encoded = np.array(list(map(self.freq_counts.__getitem__, x)))
        lbl_encoded = self.lbl_encoder.transform(freq_encoded)
        return lbl_encoded

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)


class DataFrameParser(object):
    """ Transform dataframe to numpy array for modeling. Not a reversible process.
        It will reshuffle the columns according to datatype: binary->categorical->numerical
        Encoding:
            + Binary variables will be coded as 0, 1
            + Small categorical variables will be label encoded as integers.
            + Categorical variables with large cardinalities will go through count/frequency encoding before label encoding.
            + Numerical will be standardized.
        NaN handling:
            + Fill with mean for numerical.
    """
    def __init__(self, max_cardinality=128):
        self.max_cardinality = max_cardinality
        self.binary_columns = list()
        self.categorical_columns = list() # variable name to mode mapping
        self._cards = list()
        self.numerical_columns = list()
        self.need_freq_encoding = set()
        self.need_int_encoding = list()
        self.need_bin_int = list()

    def fit(self, dataframe, threshold):

        self.new_dataframe = dataframe.copy()

        self._original_order = self.new_dataframe.columns.tolist()
        self._original_column_to_dtype = column_to_dtype = self.new_dataframe.dtypes.to_dict()

        # sort through columns in dataframe.
        for column, datatype in column_to_dtype.items():
            if datatype in ['O', '<U32']:
                cardinality = self.new_dataframe[column].nunique(dropna=False)
                if cardinality == 2:
                    self.binary_columns.append(column)
                else:
                    self.categorical_columns.append(column)
                    if cardinality > self.max_cardinality:
                        self.need_freq_encoding.add(column)

            elif np.issubdtype(datatype, np.integer) and self.new_dataframe[column].nunique() == 2:
                self.binary_columns.append(column)
                self.need_bin_int.append(column)

            elif np.issubdtype(datatype, np.integer) and self.new_dataframe[column].nunique() <= 25 \
                    and self.new_dataframe[column].nunique() >= 3:
                self.categorical_columns.append(column)
                self.need_int_encoding.append(column)

            else:
                self.numerical_columns.append(column)
                counts = self.new_dataframe[column].value_counts()
                repeated_entries = counts[counts > threshold * len(self.new_dataframe[column])].index.tolist()

                if len(repeated_entries) == 1:
                    new_column_name = 'Binary_' + column
                    self.binary_columns.append('Binary_' + column)
                    self.need_bin_int.append('Binary_' + column)
                    self.new_dataframe[new_column_name] = \
                        self.new_dataframe[column].apply(lambda x: repeated_entries.index(x) + 1 if x in repeated_entries else 0)
                    self.new_dataframe[new_column_name] = self.new_dataframe[new_column_name].astype(int)

                if len(repeated_entries) >= 2 and len(repeated_entries) <= 25:
                    new_column_name = 'Cate_' + column
                    self.categorical_columns.append('Cate_' + column)
                    self.need_int_encoding.append('Cate_' + column)
                    self.new_dataframe[new_column_name] = \
                        self.new_dataframe[column].apply(lambda x: repeated_entries.index(x) + 1 if x in repeated_entries else 0)
                    self.new_dataframe[new_column_name] = self.new_dataframe[new_column_name].astype(int)

        self._column_order = self.binary_columns + self.categorical_columns + self.numerical_columns

        # fit encoders
        encoders = dict()
        for column in self.binary_columns:
            if self.new_dataframe[column].dtype == int:
                encoders[column] = LabelEncoder().fit_bin_int(self.new_dataframe[column].astype(int))
            else:
                encoders[column] = LabelEncoder().fit(self.new_dataframe[column].astype(str))

        for column in self.categorical_columns:
            if column in self.need_freq_encoding:
                encoders[column] = FreqLabelEncoder().fit(self.new_dataframe[column].astype(str))
            elif column in self.need_int_encoding:
                encoders[column] = LabelEncoder().fit(self.new_dataframe[column].astype(int))
            else:
                encoders[column] = LabelEncoder().fit(self.new_dataframe[column].astype(str))
            self._cards.append(len(encoders[column]))

        for column in self.numerical_columns:
            encoders[column] = StandardScaler().fit(dataframe[column])

        self._embeds = [int(min(600, 1.6 * card ** .5)) for card in self._cards]
        self.encoders = encoders
        self.new_df = dataframe

        return self

    def transform(self):
        df = self.new_dataframe[self._column_order].copy()
        for column, encoder in self.encoders.items():
            if column in self.numerical_columns:
                df[column] = encoder.fit_transform(df[column])

            elif column in self.need_int_encoding:
                df[column] = encoder.fit_transform(df[column].astype(int))

            elif column in self.need_bin_int:
                df[column] = encoder.fit_int_transform(df[column].astype(int))

            else:
                df[column] = encoder.fit_transform(df[column].astype(str))

        df.columns = self._column_order

        return df.values

    def invert_fit(self, encoded_table):
        decoded_table = encoded_table[self._column_order].copy()
        for column, encoder in self.encoders.items():
            if column in self.numerical_columns:
                decoded_table[column] = StandardScaler().fit_invert(self.new_dataframe[column], encoded_table[column])

            elif column in self.binary_columns and np.issubdtype(self.new_dataframe[column].dtype, np.integer) == True:
                decoded_table[column] = encoded_table[column].astype(int)

            elif column in self.need_int_encoding:
                decoded_table[column] = LabelEncoder().fit_invert(self.new_dataframe[column].astype(int), encoded_table[column])

            else:
                decoded_table[column] = LabelEncoder().fit_invert(self.new_dataframe[column].astype(str), encoded_table[column])

        return decoded_table

    @property
    def n_bins(self): return len(self.binary_columns)

    @property
    def n_cats(self): return len(self.categorical_columns)

    @property
    def n_nums(self): return len(self.numerical_columns)

    @property
    def cards(self): return self._cards

    @property
    def embeds(self): return self._embeds

    def datatype_info(self): return {'n_bins': self.n_bins, 'n_cats': self.n_cats, 'n_nums': self.n_nums, 'cards': self._cards}

    def column_name(self): return self._column_order


# ============================================================================
# DEAPSTACK RECONSTRUCTION COMPONENTS
# ============================================================================

def _make_mlp_layers(num_units):
    """Helper to create sequential linear layers."""
    layers = nn.ModuleList([
        nn.Linear(in_features, out_features)
        for in_features, out_features in zip(num_units, num_units[1:])
    ])
    return layers

class DeapStackReconstructor(nn.Module):
    """Unified decoder with multi-head outputs for reconstruction."""

    def __init__(self, embedding_dim, n_bins, n_cats, n_nums, cards,
                 hidden_size=128, num_decoder_layers=2):
        super().__init__()

        # Adapter layer
        self.adapter = nn.Linear(embedding_dim, hidden_size)

        # Decoder layers
        self.decoders = _make_mlp_layers([hidden_size] * (num_decoder_layers + 1))

        # Store dimensions
        self.n_bins = n_bins
        self.n_cats = n_cats
        self.n_nums = n_nums

        # Output heads
        self.bins_linear = nn.Linear(hidden_size, n_bins) if n_bins > 0 else None
        self.cats_linears = nn.ModuleList([nn.Linear(hidden_size, card) for card in cards])
        self.nums_linear = nn.Linear(hidden_size, n_nums) if n_nums > 0 else None

    def forward(self, embeddings, num_min_values=None, num_max_values=None):
        # Adapter
        x = F.relu(self.adapter(embeddings))

        # Decoder layers
        for layer in self.decoders:
            x = F.relu(layer(x))

        # Output heads
        outputs = {}

        if self.bins_linear:
            outputs['bins'] = self.bins_linear(x)

        if self.cats_linears:
            outputs['cats'] = [linear(x) for linear in self.cats_linears]

        if self.nums_linear:
            nums_output = self.nums_linear(x)
            # Clamp to observed min/max (avoid in-place operation)
            if num_min_values is not None and num_max_values is not None:
                nums_output = torch.clamp(nums_output, min=num_min_values, max=num_max_values)
            outputs['nums'] = nums_output

        return outputs

def compute_reconstruction_loss(inputs, reconstruction, n_bins, n_cats, n_nums):
    """Compute multi-task reconstruction loss."""
    reconstruction_losses = []

    # Binary cross-entropy for bins
    if 'bins' in reconstruction and n_bins > 0:
        bins = inputs[:, :n_bins]
        loss_bins = F.binary_cross_entropy_with_logits(reconstruction['bins'], bins)
        reconstruction_losses.append(loss_bins)

    # Cross-entropy for categoricals
    if 'cats' in reconstruction and n_cats > 0:
        cats = inputs[:, n_bins:n_bins+n_cats]
        cats_losses = []
        for i in range(len(reconstruction['cats'])):
            cats_losses.append(F.cross_entropy(reconstruction['cats'][i], cats[:, i].long()))
        reconstruction_losses.append(torch.stack(cats_losses).mean())

    # MSE for numericals
    if 'nums' in reconstruction and n_nums > 0:
        nums = inputs[:, n_bins+n_cats:n_bins+n_cats+n_nums]
        loss_nums = F.mse_loss(reconstruction['nums'], nums)
        reconstruction_losses.append(loss_nums)

    return torch.stack(reconstruction_losses).mean()

# ============================================================================
# EVALUATION FRAMEWORK
# ============================================================================

# evaluation methods: 
# 1, downstream performance: 
#       --train downstream model on train embedding, test on test embedding. 
#       --determine target task based on the dataset: last column of table is target. Must handle unseen categories and missing values.
#       --Metrics: accuracy, precision, recall, f1-score, roc-auc (classification), R2 (regression)
#       --Models: Logistic regression. MLP. XGBoost
#       --Output: one data frame with columns: downstream_model, accuracy, precision, recall, f1-score, roc-auc (classification), R2 (regression)
# 2, reconstruction of full column.
#       --train reconstruction head on train embedding, test on train embedding 
#       --first fit a preprocessor on the joint X_train and X_test, encode categorical columns with one-hot encoding, encode numerical columsn with minimax and impute missing values.
#        --Models: MLP (weak, 2 layers, highlight quality of embedding)
#       --Train the MLP to reconstruct original column values from train embedding, then test its performance on test embedding.
#       --metrics: R2/RMSE, Acc(categorical columns)
#       --Output: one data frame with columns: downstream_model, Acc(categorical columns), R2/RMSE (numerical columns)
# 3, clustering, train on train embedding, test on test embedding
#       --metrics: ARI, silhouette score
#       --use K = true number classes as given by target column. Also run a sweep k∈{2,4,6,8}; report best ARI to show robustness.
#       --Models: KNN
#       --Output: one data frame with columns: k value, ARI, silhouette score
# 4, embedding quality, directly test on test embedding
#       --directly compute measurements on test embedding. 
#       --Output: one data frame with columns: 
def reshape_embedding_to_2d(embedding):
    """Helper function to reshape embeddings to 2D for models that can't handle 3D."""
    if embedding is None:
        return None
        
    # Handle various input types
    if isinstance(embedding, pd.DataFrame):
        return embedding.values
        
    # Convert to numpy array if not already
    if not isinstance(embedding, np.ndarray):
        try:
            embedding = np.array(embedding)
        except:
            return embedding
            
    # Reshape 3D embeddings to 2D
    if len(embedding.shape) == 3:
        N, l, d = embedding.shape
        return embedding.reshape(N, l * d)
    else:
        return embedding

def evaluate_embeddings(X_train, y_train, X_test, y_test, train_embedding, test_embedding, metrics_list):
    """
    Evaluate a model using provided metric calculation functions.
    
    Parameters:
    -----------
    X_train : pd.DataFrame - Training features
    y_train : pd.Series - Training target
    X_test : pd.DataFrame - Test features
    y_test : pd.Series - Test target
    train_embedding : np.ndarray or None - Pre-computed training embeddings
    test_embedding : np.ndarray or None - Pre-computed test embeddings
    metrics_list : list of tuples (metric_name, metric_function)
        Each metric_function takes (X_train, y_train, X_test, y_test, train_embedding, test_embedding)
    
    Returns:
    --------
    dict: Dictionary mapping metric names to dataframes with results
    """
    results = {}
    
    for metric_name, metric_function in metrics_list:
        try:
            print(f"Calculating metric: {metric_name}")
            metric_df = metric_function(X_train, y_train, X_test, y_test, train_embedding, test_embedding)
            
            results[metric_name] = metric_df
            
            if metric_df is not None:
                print(f"Successfully calculated {metric_name}, shape: {metric_df.shape}")
            else:
                print(f"Warning: Metric {metric_name} returned None")
        except Exception as e:
            import traceback
            print(f"Error calculating metric {metric_name}: {e}")
            traceback.print_exc()
    
    return results

# Example metric calculation functions
def classification_report_metric(X_train, y_train, X_test, y_test, train_embedding=None, test_embedding=None):
    """
    Evaluates downstream performance using multiple models on embeddings.
    Trains Logistic Regression, MLP, and XGBoost on train embeddings and evaluates on test embeddings.
    Handles both classification and regression tasks based on the target data type.
    
    Parameters:
    -----------
    X_train : pd.DataFrame - Training features (not used directly)
    y_train : pd.Series - Training target
    X_test : pd.DataFrame - Test features (not used directly)
    y_test : pd.Series - Test target
    train_embedding : np.ndarray - Pre-computed training embeddings
    test_embedding : np.ndarray - Pre-computed test embeddings
    
    Returns:
    --------
    pd.DataFrame: Results dataframe with metrics for each model
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, r2_score
    from sklearn.preprocessing import LabelEncoder
    # Try importing xgboost, but fall back to sklearn if not available
    try:
        import xgboost as xgb
        has_xgboost = True
    except ImportError:
        # Fall back to RandomForest if XGBoost is not available
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        has_xgboost = False
        print("Warning: XGBoost not installed. Using RandomForest instead. Install with: pip install xgboost")
    import numpy as np
    import pandas as pd
    
    # Use embeddings as features, or fall back to raw features
    if train_embedding is not None and test_embedding is not None:
        # Reshape to 2D if 3D
        X_train_features = reshape_embedding_to_2d(train_embedding)
        X_test_features = reshape_embedding_to_2d(test_embedding)
    else:
        # Use raw features when no embeddings are provided
        X_train_features = X_train.select_dtypes(include=[np.number]).fillna(0)
        X_test_features = X_test.select_dtypes(include=[np.number]).fillna(0)
    
    # Handle missing values in features
    if isinstance(X_train_features, np.ndarray) and np.isnan(X_train_features).any():
        X_train_features = np.nan_to_num(X_train_features)
    if isinstance(X_test_features, np.ndarray) and np.isnan(X_test_features).any():
        X_test_features = np.nan_to_num(X_test_features)
    
    # Determine if this is a classification or regression task
    is_classification = False
    label_encoder = None
    
    # Check if target is categorical or continuous
    if pd.api.types.is_numeric_dtype(y_train) and len(np.unique(y_train)) / len(y_train) < 0.05:
        is_classification = True
    elif not pd.api.types.is_numeric_dtype(y_train) or len(np.unique(y_train)) <= 10:
        is_classification = True
        # Encode categorical labels
        from utils import SafeLabelEncoder
        label_encoder = SafeLabelEncoder()
        y_train = label_encoder.fit_transform(y_train)
        y_test = label_encoder.transform(y_test)
    
    # Initialize models based on task type
    models = {}
    if is_classification:
        models = {
            'LogisticRegression': LogisticRegression(max_iter=2000, random_state=42),
            'MLP': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        }
        # Add XGBoost if available, otherwise use RandomForest
        if has_xgboost:
            from sklearn.model_selection import GridSearchCV
            
            # Define parameter grid for XGBoost
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.3]
            }
            
            # Create base XGBoost model and set up grid search
            base_model = xgb.XGBClassifier(random_state=42)
            scoring = 'accuracy'
            
            # Ensure we don't have more folds than samples
            cv_folds = min(5, len(X_train_features))
            if cv_folds < 2:
                cv_folds = 2  # Minimum 2 folds for cross-validation
            
            # Perform grid search with cross-validation
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1 # Use all available cores
            )
            
            # Add the grid search model to our models dictionary
            models['XGBoost_best'] = grid_search
        else:
            models['RandomForest'] = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        models = {
            'LogisticRegression': LogisticRegression(max_iter=2000, random_state=42),  # Can still use for regression
            'MLP': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        }
        # Add XGBoost if available, otherwise use RandomForest
        if has_xgboost:
            from sklearn.model_selection import GridSearchCV
            
            # Define parameter grid for XGBoost
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.3]
            }
            
            # Create base XGBoost model and set up grid search
            base_model = xgb.XGBRegressor(random_state=42)
            scoring = 'r2'
            
            # Ensure we don't have more folds than samples
            cv_folds = min(5, len(X_train_features))
            if cv_folds < 2:
                cv_folds = 2  # Minimum 2 folds for cross-validation
            
            # Perform grid search with cross-validation
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1 # Use all available cores
            )
            
            # Add the grid search model to our models dictionary
            models['XGBoost_best'] = grid_search
        else:
            models['RandomForest'] = RandomForestRegressor(n_estimators=100, random_state=42)
    
    results = []
    
    # Train and evaluate each model
    for model_name, model in models.items():
        try:
            # Fit the model
            model.fit(X_train_features, y_train)
            
            # Generate predictions
            y_pred = model.predict(X_test_features)
            
            # Calculate metrics based on task type
            metrics = {'downstream_model': model_name}
            
            if is_classification:
                # For multi-class, need to handle differently
                is_multiclass = len(np.unique(y_train)) > 2
                
                # Basic metrics
                metrics['accuracy'] = accuracy_score(y_test, y_pred)
                
                # For binary or multiclass with average
                if is_multiclass:
                    metrics['precision'] = precision_score(y_test, y_pred, average='macro', zero_division=0)
                    metrics['recall'] = recall_score(y_test, y_pred, average='macro', zero_division=0)
                    metrics['f1_score'] = f1_score(y_test, y_pred, average='macro', zero_division=0)
                else:
                    metrics['precision'] = precision_score(y_test, y_pred, zero_division=0)
                    metrics['recall'] = recall_score(y_test, y_pred, zero_division=0)
                    metrics['f1_score'] = f1_score(y_test, y_pred, zero_division=0)
                
                # ROC-AUC if supported by the model and for binary classification
                if hasattr(model, "predict_proba") and not is_multiclass:
                    y_prob = model.predict_proba(X_test_features)[:, 1]
                    metrics['roc_auc'] = roc_auc_score(y_test, y_prob)
                elif hasattr(model, "predict_proba") and is_multiclass:
                    # For multiclass, we use the OvR approach
                    y_prob = model.predict_proba(X_test_features)
                    try:
                        metrics['roc_auc'] = roc_auc_score(y_test, y_prob, multi_class='ovr', average='macro')
                    except ValueError:
                        # If ROC AUC calculation fails (e.g., missing classes), use a default value
                        print("Warning: Could not calculate ROC AUC score, using NaN")
                        metrics['roc_auc'] = np.nan
                else:
                    metrics['roc_auc'] = np.nan
            else:
                # Regression metrics
                metrics['R2'] = r2_score(y_test, y_pred)
            
            results.append(metrics)
            
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
            continue
    
    # Convert results to DataFrame
    result_df = pd.DataFrame(results)
    
    # Replace NaN values with 0
    result_df = result_df.fillna(0)
    
    return result_df

def reconstruction_metric(X_train, y_train, X_test, y_test, train_embedding=None, test_embedding=None):
    """
    Evaluates reconstruction using DeapStack decoder with unified multi-head architecture.

    Architecture: Embedding → Adapter → Decoder Layers → Output Heads (bins/cats/nums)

    Returns:
        pd.DataFrame with avg_categorical_accuracy, avg_numerical_r2, avg_numerical_rmse
    """
    from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
    import numpy as np
    import pandas as pd

    # Handle missing embeddings
    if train_embedding is None or test_embedding is None:
        return pd.DataFrame({
            'downstream_model': ['DeapStack_Reconstruction'],
            'avg_categorical_accuracy': [np.nan],
            'avg_numerical_r2': [np.nan],
            'avg_numerical_rmse': [np.nan]
        })

    # Reshape embeddings to 2D
    train_embedding = reshape_embedding_to_2d(train_embedding)
    test_embedding = reshape_embedding_to_2d(test_embedding)

    # Handle NaN in embeddings
    if isinstance(train_embedding, np.ndarray) and np.isnan(train_embedding).any():
        train_embedding = np.nan_to_num(train_embedding)
    if isinstance(test_embedding, np.ndarray) and np.isnan(test_embedding).any():
        test_embedding = np.nan_to_num(test_embedding)

    try:
        # STEP 1: Preprocess data with DataFrameParser
        threshold = 0.05  # Threshold for detecting repeated numerical values

        # Fit parser on training data
        parser_train = DataFrameParser().fit(X_train, threshold)
        X_train_processed = parser_train.transform()
        X_train_tensor = torch.tensor(X_train_processed.astype('float32'))

        # Fit parser on test data (same structure, sees test categories)
        parser_test = DataFrameParser().fit(X_test, threshold)
        X_test_processed = parser_test.transform()
        X_test_tensor = torch.tensor(X_test_processed.astype('float32'))

        # Get datatype info from training parser
        datatype_info = parser_train.datatype_info()
        n_bins = datatype_info['n_bins']
        n_cats = datatype_info['n_cats']
        n_nums = datatype_info['n_nums']
        cards = datatype_info['cards']

        print(f"Data types detected: {n_bins} binary, {n_cats} categorical, {n_nums} numerical")

        # STEP 2: Initialize model
        embedding_dim = train_embedding.shape[1]
        model = DeapStackReconstructor(
            embedding_dim=embedding_dim,
            n_bins=n_bins,
            n_cats=n_cats,
            n_nums=n_nums,
            cards=cards,
            hidden_size=128,
            num_decoder_layers=2
        )

        # STEP 3: Training setup
        device = torch.device('cpu')  # Use CPU for compatibility
        model.to(device)

        train_embedding_tensor = torch.tensor(train_embedding.astype('float32')).to(device)
        X_train_tensor = X_train_tensor.to(device)

        # Compute min/max for numerical columns (for clamping)
        if n_nums > 0:
            num_min_values, _ = torch.min(X_train_tensor[:, n_bins+n_cats:], dim=0)
            num_max_values, _ = torch.max(X_train_tensor[:, n_bins+n_cats:], dim=0)
        else:
            num_min_values, num_max_values = None, None

        # Training hyperparameters
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        n_epochs = 500
        batch_size = min(256, max(32, len(train_embedding) // 4))
        patience = 50
        best_loss = float('inf')
        patience_counter = 0

        # STEP 4: Training loop
        print(f"Training decoder for {n_epochs} epochs (batch_size={batch_size})...")
        model.train()

        for epoch in range(n_epochs):
            # Mini-batch training
            indices = torch.randperm(len(train_embedding_tensor))[:batch_size]
            batch_embeddings = train_embedding_tensor[indices]
            batch_data = X_train_tensor[indices]

            # Forward pass
            outputs = model(batch_embeddings, num_min_values, num_max_values)

            # Compute loss
            loss = compute_reconstruction_loss(batch_data, outputs, n_bins, n_cats, n_nums)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Early stopping
            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1} (loss={best_loss:.4f})")
                    break

            # Print progress every 50 epochs
            if (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}")

        # STEP 5: Evaluation on test set
        print("Evaluating on test set...")
        model.eval()
        test_embedding_tensor = torch.tensor(test_embedding.astype('float32')).to(device)

        with torch.no_grad():
            outputs = model(test_embedding_tensor, num_min_values, num_max_values)

        # STEP 6: Compute metrics
        metrics = {'downstream_model': 'DeapStack_Reconstruction'}

        # Categorical accuracy
        if n_cats > 0:
            cats_true = X_test_tensor[:, n_bins:n_bins+n_cats].cpu().numpy()
            categorical_accuracies = []

            for i in range(n_cats):
                # Apply softmax and argmax
                cats_pred = torch.argmax(F.softmax(outputs['cats'][i], dim=1), dim=1).cpu().numpy()
                cats_true_i = cats_true[:, i].astype(int)
                acc = accuracy_score(cats_true_i, cats_pred)
                categorical_accuracies.append(acc)
                print(f"  Categorical column {i}: accuracy = {acc:.3f}")

            metrics['avg_categorical_accuracy'] = np.mean(categorical_accuracies)
        else:
            metrics['avg_categorical_accuracy'] = np.nan

        # Numerical R2 and RMSE
        if n_nums > 0:
            nums_true = X_test_tensor[:, n_bins+n_cats:].cpu().numpy()
            nums_pred = outputs['nums'].cpu().numpy()

            numerical_r2_scores = []
            numerical_rmse_scores = []

            for i in range(n_nums):
                r2 = r2_score(nums_true[:, i], nums_pred[:, i])
                rmse = np.sqrt(mean_squared_error(nums_true[:, i], nums_pred[:, i]))
                numerical_r2_scores.append(r2)
                numerical_rmse_scores.append(rmse)
                print(f"  Numerical column {i}: R2 = {r2:.3f}, RMSE = {rmse:.3f}")

            metrics['avg_numerical_r2'] = np.mean(numerical_r2_scores)
            metrics['avg_numerical_rmse'] = np.mean(numerical_rmse_scores)
        else:
            metrics['avg_numerical_r2'] = np.nan
            metrics['avg_numerical_rmse'] = np.nan

        metrics['num_categorical_columns'] = n_cats
        metrics['num_numerical_columns'] = n_nums

        return pd.DataFrame([metrics])

    except Exception as e:
        print(f"Error in reconstruction metric: {e}")
        import traceback
        traceback.print_exc()

        return pd.DataFrame({
            'downstream_model': ['DeapStack_Reconstruction'],
            'avg_categorical_accuracy': [np.nan],
            'avg_numerical_r2': [np.nan],
            'avg_numerical_rmse': [np.nan],
            'error': [str(e)]
        })

def clustering_metric(X_train, y_train, X_test, y_test, train_embedding=None, test_embedding=None):
    """
    Evaluates clustering performance on embeddings using KNN.
    Uses the true number of classes from y_test and also sweeps over k values {2,4,6,8}.
    
    Parameters:
    -----------
    X_train : pd.DataFrame - Training features (not used directly)
    y_train : pd.Series - Training target
    X_test : pd.DataFrame - Test features (not used directly)
    y_test : pd.Series - Test target
    train_embedding : np.ndarray - Pre-computed training embeddings
    test_embedding : np.ndarray - Pre-computed test embeddings
    
    Returns:
    --------
    pd.DataFrame: Results with k values, ARI, and silhouette scores
    """
    from sklearn.cluster import KMeans  # Add KMeans for actual clustering
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    import numpy as np
    import pandas as pd
    
    # Handle missing values and reshape
    if train_embedding is None or test_embedding is None:
        print("Skipping clustering - embeddings not provided")
        return pd.DataFrame({
            'k': ['skipped'],
            'is_true_k': [False],
            'ARI': [np.nan],
            'silhouette_score': [np.nan]
        })
    
    # Reshape to 2D if 3D
    train_embedding = reshape_embedding_to_2d(train_embedding)
    test_embedding = reshape_embedding_to_2d(test_embedding)
    
    if isinstance(train_embedding, np.ndarray) and np.isnan(train_embedding).any():
        train_embedding = np.nan_to_num(train_embedding)
    if isinstance(test_embedding, np.ndarray) and np.isnan(test_embedding).any():
        test_embedding = np.nan_to_num(test_embedding)
    
    # Encode target if it's categorical
    if not pd.api.types.is_numeric_dtype(y_train) or len(np.unique(y_train)) <= 20:
        from utils import SafeLabelEncoder
        label_encoder = SafeLabelEncoder()
        y_train_encoded = label_encoder.fit_transform(y_train)
        y_test_encoded = label_encoder.transform(y_test) if y_test is not None else None
    else:
        y_train_encoded = y_train
        y_test_encoded = y_test
    
    # Get true number of classes
    true_k = len(np.unique(y_test_encoded))
    
    # Define k values for sweep - use true k plus sweep values
    k_values = [2, 4, 6, 8]
    if true_k not in k_values:
        k_values.append(true_k)
    k_values = sorted(k_values)
    
    results = []
    best_ari = -1
    best_k = None
    
    # Run clustering for each k value
    for k in k_values:
        try:
            # Ensure k is valid (not larger than number of samples or less than 2)
            if k > test_embedding.shape[0] or k < 2:
                continue
            
            # Use KMeans for clustering (not KNN which is for classification)
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            y_pred = kmeans.fit_predict(test_embedding)
            
            # Calculate metrics
            ari = adjusted_rand_score(y_test_encoded, y_pred)
            
            # Calculate silhouette score if k >= 2 and we have enough samples
            if k >= 2 and test_embedding.shape[0] > k:
                try:
                    silhouette = silhouette_score(test_embedding, y_pred)
                except Exception:
                    silhouette = np.nan
            else:
                silhouette = np.nan
            
            # Track best ARI
            if ari > best_ari:
                best_ari = ari
                best_k = k
            
            # Store results
            results.append({
                'k': k,
                'is_true_k': k == true_k,
                'ARI': ari,
                'silhouette_score': silhouette
            })
            
        except Exception as e:
            print(f"Error evaluating clustering with k={k}: {e}")
            continue
    
    # Add a summary row with the best result for robustness reporting
    if best_k is not None:
        results.append({
            'k': 'best',
            'is_true_k': best_k == true_k,
            'ARI': best_ari,
            'silhouette_score': next((r['silhouette_score'] for r in results if r['k'] == best_k), np.nan)
        })
    
    # Convert results to DataFrame
    result_df = pd.DataFrame(results)
    
    return result_df

def embedding_quality_metric(X_train, y_train, X_test, y_test, train_embedding=None, test_embedding=None):
    """
    Evaluates the quality of embeddings directly using various metrics:
    - Mutual information between dimensions
    - Rank correlation between distance matrices
    - Percentage of active latent dimensions
    
    Parameters:
    -----------
    X_train : pd.DataFrame - Training features
    y_train : pd.Series - Training target (not used)
    X_test : pd.DataFrame - Test features
    y_test : pd.Series - Test target (not used)
    train_embedding : np.ndarray - Pre-computed training embeddings (not used)
    test_embedding : np.ndarray - Pre-computed test embeddings (used for evaluation)
    
    Returns:
    --------
    pd.DataFrame: Results with embedding quality metrics
    """
    from scipy import stats
    from scipy.spatial.distance import pdist, squareform
    from sklearn.metrics import mutual_info_score
    import numpy as np
    import pandas as pd
    
    # Handle missing values
    if test_embedding is None:
        print("Skipping embedding quality - embeddings not provided")
        return pd.DataFrame({
            'metric_name': ['embedding_quality'],
            'avg_mutual_information': [np.nan],
            'rank_correlation': [np.nan],
            'rank_correlation_p_value': [np.nan],
            'percent_active_dimensions': [np.nan],
            'mean_dimension_variance': [np.nan],
            'max_dimension_variance': [np.nan],
            'min_dimension_variance': [np.nan],
            'dimension_variance_ratio': [np.nan],
            'mean_entropy': [np.nan]
        })
    
    # Reshape to 2D if 3D
    test_embedding = reshape_embedding_to_2d(test_embedding)
    
    if isinstance(test_embedding, np.ndarray) and np.isnan(test_embedding).any():
        test_embedding = np.nan_to_num(test_embedding)
    
    # 1. Compute mutual information between dimensions
    def compute_mutual_information_matrix(embeddings):
        # Reshape if needed
        if len(embeddings.shape) == 3:
            N, l, d = embeddings.shape
            embeddings = embeddings.reshape(N, l * d)
        else:
            d = embeddings.shape[1]
        
        # Compute MI for each pair of dimensions
        mi_matrix = np.zeros((d, d))
        for i in range(d):
            for j in range(i+1, d):  # compute only upper triangle
                # Fix: Use a more reliable method for continuous data rather than binning
                try:
                    # Calculate correlation instead of MI for continuous data
                    corr = np.abs(np.corrcoef(embeddings[:, i], embeddings[:, j])[0, 1])
                    mi_matrix[i, j] = corr
                    mi_matrix[j, i] = corr  # symmetric
                except Exception:
                    mi_matrix[i, j] = 0
                    mi_matrix[j, i] = 0
        
        # Calculate average off-diagonal MI
        off_diag_indices = np.where(~np.eye(d, dtype=bool))
        avg_mi = np.mean(mi_matrix[off_diag_indices])
        
        return mi_matrix, avg_mi
    
    # 2. Compute rank correlation between distance matrices
    def compute_rank_correlation(original_data, embeddings):
        try:
            # Only use numeric columns from the original data
            numeric_df = original_data.select_dtypes(include=[np.number])
            
            # Handle missing values if any
            numeric_df = numeric_df.fillna(numeric_df.mean())
            
            # Compute distance matrices
            original_distances = pdist(numeric_df.values, metric='euclidean')
            embedding_distances = pdist(embeddings, metric='euclidean')
            
            # Compute rank correlation between distance matrices
            correlation, p_value = stats.spearmanr(original_distances, embedding_distances)
            
            return correlation, p_value
        except Exception as e:
            print(f"Error computing rank correlation: {e}")
            return np.nan, np.nan
    
    # 3. Calculate percentage of active dimensions
    def compute_active_dimensions(embeddings):
        # Reshape if needed
        if len(embeddings.shape) == 3:
            N, l, d = embeddings.shape
            embeddings = embeddings.reshape(N, l * d)
        
        # Calculate variance for each dimension
        variances = np.var(embeddings, axis=0)
        
        # Identify active dimensions (using a threshold)
        threshold = 0.01 * np.max(variances)  # 1% of max variance as threshold
        active_dims = np.where(variances >= threshold)[0]
        
        percent_active = (len(active_dims) / embeddings.shape[1]) * 100
        
        return percent_active, variances
    
    try:
        # Compute all metrics
        mi_matrix, avg_mutual_info = compute_mutual_information_matrix(test_embedding)
        rank_corr, p_value = compute_rank_correlation(X_test, test_embedding)
        percent_active, variances = compute_active_dimensions(test_embedding)
        
        # Fix: Safer entropy calculation
        try:
            # Use a more reliable method to calculate entropy
            from scipy.stats import entropy
            # First normalize the data within each dimension
            normalized_data = np.zeros_like(test_embedding)
            for i in range(test_embedding.shape[1]):
                col = test_embedding[:, i]
                col_min, col_max = np.min(col), np.max(col)
                if col_max > col_min:
                    normalized_data[:, i] = (col - col_min) / (col_max - col_min)
            
            # Discretize for entropy calculation
            bins = 10
            discretized = np.floor(normalized_data * bins).astype(int)
            # Calculate entropy
            entropies = np.array([entropy(np.bincount(discretized[:, i], minlength=bins)) 
                                 for i in range(test_embedding.shape[1])])
            avg_entropy = np.mean(entropies)
        except Exception:
            avg_entropy = np.nan
        
        # Create result dictionary
        result = {
            'metric_name': 'embedding_quality',
            'avg_mutual_information': avg_mutual_info,
            'rank_correlation': rank_corr,
            'rank_correlation_p_value': p_value,
            'percent_active_dimensions': percent_active,
            'mean_dimension_variance': np.mean(variances),
            'max_dimension_variance': np.max(variances),
            'min_dimension_variance': np.min(variances),
            'dimension_variance_ratio': np.min(variances) / np.max(variances) if np.max(variances) > 0 else 0,
            'mean_entropy': avg_entropy
        }
        
        # Convert to DataFrame
        result_df = pd.DataFrame([result])
        
        return result_df
        
    except Exception as e:
        print(f"Error calculating embedding quality metrics: {e}")
        import traceback
        traceback.print_exc()
        
        # Return empty DataFrame with expected columns
        return pd.DataFrame({
            'metric_name': ['embedding_quality'],
            'avg_mutual_information': [np.nan],
            'rank_correlation': [np.nan],
            'rank_correlation_p_value': [np.nan],
            'percent_active_dimensions': [np.nan],
            'mean_dimension_variance': [np.nan],
            'max_dimension_variance': [np.nan],
            'min_dimension_variance': [np.nan],
            'dimension_variance_ratio': [np.nan],
            'mean_entropy': [np.nan]
        })

def run_evaluation(input_folder, output_folder, embedding_folder=None):
    """
    Run evaluation on datasets with their embeddings.
    
    Parameters:
    -----------
    input_folder : str
        Path to the folder with the original datasets
    output_folder : str
        Path where evaluation results will be saved
    embedding_folder : str, optional
        Path to pre-computed embeddings
    """
    # Define the metrics to calculate
    metrics = [
        #('classification_report', classification_report_metric),
        ('reconstruction', reconstruction_metric),
        #('clustering', clustering_metric),
        #('embedding_quality', embedding_quality_metric),
        # Add more metrics as needed
    ]
    
    # Define the evaluation function that accepts embeddings
    def eval_function(X_train, y_train, X_test, y_test, train_embedding, test_embedding):
        return evaluate_embeddings(X_train, y_train, X_train, y_train, 
                                   train_embedding, train_embedding, metrics)
    
    # Run the evaluation
    eval_tables(
        input_folder=input_folder,
        output_folder=output_folder,
        eval_function=eval_function,
        embedding_folder=embedding_folder,
        skip_existing=False
    )

# Example usage
if __name__ == "__main__":
    # Define directories
    input_dir = "/work/nvme/bdqh/tfm/LTM/data_benchmark/openml_ctr23"
    output_dir = "/work/nvme/bdqh/tfm/LTM/outputs/evaluation/openml-ctr23" 
    embedding_dir = "/work/nvme/bdqh/tfm/LTM/outputs/embeddings/openml-ctr23"
    
    # Run evaluation with embeddings
    run_evaluation(
        input_dir, 
        output_dir,
        embedding_folder=embedding_dir,
    )
    
    print("Evaluation complete!")
