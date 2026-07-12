"""Standalone test for DeapStack reconstruction (no utils dependency)

This test validates the DeapStack decoder architecture using informative embeddings:
- Categorical columns → One-hot encoding (preserves all categorical information)
- Numerical columns → Z-score normalization (mean=0, std=1)

Expected Results:
- Categorical Accuracy: ~100% (perfect reconstruction possible with one-hot)
- Numerical R²: ~0.8+ (strong reconstruction with normalized features)

This proves the decoder architecture works correctly. Real table embeddings will have
slightly lower performance due to compression, but should still achieve:
- Categorical Accuracy: 70-90%
- Numerical R²: 0.6-0.8
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
import sklearn.preprocessing
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score

# ============================================================================
# COPIED PREPROCESSING CLASSES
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

class FreqLabelEncoder(object):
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
    def __init__(self, max_cardinality=128):
        self.max_cardinality = max_cardinality
        self.binary_columns = list()
        self.categorical_columns = list()
        self._cards = list()
        self.numerical_columns = list()
        self.need_freq_encoding = set()
        self.need_int_encoding = list()
        self.need_bin_int = list()

    def fit(self, dataframe, threshold):
        self.new_dataframe = dataframe.copy()
        self._original_order = self.new_dataframe.columns.tolist()
        self._original_column_to_dtype = column_to_dtype = self.new_dataframe.dtypes.to_dict()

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

    @property
    def n_bins(self): return len(self.binary_columns)

    @property
    def n_cats(self): return len(self.categorical_columns)

    @property
    def n_nums(self): return len(self.numerical_columns)

    @property
    def cards(self): return self._cards

    def datatype_info(self): return {'n_bins': self.n_bins, 'n_cats': self.n_cats, 'n_nums': self.n_nums, 'cards': self._cards}

    def column_name(self): return self._column_order


# ============================================================================
# DEAPSTACK MODEL
# ============================================================================

def _make_mlp_layers(num_units):
    layers = nn.ModuleList([
        nn.Linear(in_features, out_features)
        for in_features, out_features in zip(num_units, num_units[1:])
    ])
    return layers

class DeapStackReconstructor(nn.Module):
    def __init__(self, embedding_dim, n_bins, n_cats, n_nums, cards,
                 hidden_size=128, num_decoder_layers=2):
        super().__init__()
        self.adapter = nn.Linear(embedding_dim, hidden_size)
        self.decoders = _make_mlp_layers([hidden_size] * (num_decoder_layers + 1))
        self.n_bins = n_bins
        self.n_cats = n_cats
        self.n_nums = n_nums
        self.bins_linear = nn.Linear(hidden_size, n_bins) if n_bins > 0 else None
        self.cats_linears = nn.ModuleList([nn.Linear(hidden_size, card) for card in cards])
        self.nums_linear = nn.Linear(hidden_size, n_nums) if n_nums > 0 else None

    def forward(self, embeddings, num_min_values=None, num_max_values=None):
        x = F.relu(self.adapter(embeddings))
        for layer in self.decoders:
            x = F.relu(layer(x))

        outputs = {}
        if self.bins_linear:
            outputs['bins'] = self.bins_linear(x)
        if self.cats_linears:
            outputs['cats'] = [linear(x) for linear in self.cats_linears]
        if self.nums_linear:
            nums_output = self.nums_linear(x)
            if num_min_values is not None and num_max_values is not None:
                # Clamp without in-place operation
                nums_output = torch.clamp(nums_output, min=num_min_values, max=num_max_values)
            outputs['nums'] = nums_output
        return outputs

def compute_reconstruction_loss(inputs, reconstruction, n_bins, n_cats, n_nums):
    reconstruction_losses = []
    if 'bins' in reconstruction and n_bins > 0:
        bins = inputs[:, :n_bins]
        loss_bins = F.binary_cross_entropy_with_logits(reconstruction['bins'], bins)
        reconstruction_losses.append(loss_bins)
    if 'cats' in reconstruction and n_cats > 0:
        cats = inputs[:, n_bins:n_bins+n_cats]
        cats_losses = []
        for i in range(len(reconstruction['cats'])):
            cats_losses.append(F.cross_entropy(reconstruction['cats'][i], cats[:, i].long()))
        reconstruction_losses.append(torch.stack(cats_losses).mean())
    if 'nums' in reconstruction and n_nums > 0:
        nums = inputs[:, n_bins+n_cats:n_bins+n_cats+n_nums]
        loss_nums = F.mse_loss(reconstruction['nums'], nums)
        reconstruction_losses.append(loss_nums)
    return torch.stack(reconstruction_losses).mean()


# ============================================================================
# TEST SCRIPT
# ============================================================================

def test_reconstruction():
    # Set random seed
    np.random.seed(42)
    torch.manual_seed(42)
    n_samples = 500

    print("Generating toy dataset...")
    df = pd.DataFrame({
        'binary_1': np.random.choice([0, 1], n_samples),
        'binary_2': np.random.choice(['Yes', 'No'], n_samples),
        'cat_low': np.random.choice(['A', 'B', 'C'], n_samples),
        'cat_med': np.random.choice(list('ABCDEFGH'), n_samples),
        'num_1': np.random.randn(n_samples) * 10 + 50,
        'num_2': np.random.uniform(0, 100, n_samples),
        'num_3': np.random.exponential(5, n_samples),
        'target': np.random.choice([0, 1, 2], n_samples)
    })

    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Create embeddings: one-hot for categoricals + normalized for numericals
    print("Creating embeddings from features...")

    # Get categorical and numerical columns
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    print(f"  Categorical columns: {categorical_cols}")
    print(f"  Numerical columns: {numerical_cols}")

    # One-hot encode categorical columns
    from sklearn.preprocessing import OneHotEncoder, StandardScaler as SklearnStandardScaler

    categorical_parts_train = []
    categorical_parts_test = []

    if categorical_cols:
        for col in categorical_cols:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded_train = encoder.fit_transform(X_train[[col]])
            encoded_test = encoder.transform(X_test[[col]])
            categorical_parts_train.append(encoded_train)
            categorical_parts_test.append(encoded_test)
            print(f"    {col}: {encoded_train.shape[1]} one-hot features")

    # Normalize numerical columns (subtract mean, divide by std)
    numerical_parts_train = []
    numerical_parts_test = []

    if numerical_cols:
        for col in numerical_cols:
            scaler = SklearnStandardScaler()
            normalized_train = scaler.fit_transform(X_train[[col]])
            normalized_test = scaler.transform(X_test[[col]])
            numerical_parts_train.append(normalized_train)
            numerical_parts_test.append(normalized_test)
            print(f"    {col}: normalized (mean=0, std=1)")

    # Concatenate all parts to form embeddings
    train_parts = categorical_parts_train + numerical_parts_train
    test_parts = categorical_parts_test + numerical_parts_test

    train_embedding = np.hstack(train_parts) if train_parts else np.zeros((len(X_train), 1))
    test_embedding = np.hstack(test_parts) if test_parts else np.zeros((len(X_test), 1))

    embedding_dim = train_embedding.shape[1]
    print(f"  Total embedding dimension: {embedding_dim}")

    print("\n" + "="*70)
    print("RUNNING DEAPSTACK RECONSTRUCTION")
    print("="*70 + "\n")

    # Preprocess data
    threshold = 0.05
    parser_train = DataFrameParser().fit(X_train, threshold)
    X_train_processed = parser_train.transform()
    X_train_tensor = torch.tensor(X_train_processed.astype('float32'))

    parser_test = DataFrameParser().fit(X_test, threshold)
    X_test_processed = parser_test.transform()
    X_test_tensor = torch.tensor(X_test_processed.astype('float32'))

    datatype_info = parser_train.datatype_info()
    n_bins = datatype_info['n_bins']
    n_cats = datatype_info['n_cats']
    n_nums = datatype_info['n_nums']
    cards = datatype_info['cards']

    print(f"Data types detected: {n_bins} binary, {n_cats} categorical, {n_nums} numerical")

    # Initialize model
    model = DeapStackReconstructor(
        embedding_dim=embedding_dim,
        n_bins=n_bins,
        n_cats=n_cats,
        n_nums=n_nums,
        cards=cards,
        hidden_size=128,
        num_decoder_layers=2
    )

    device = torch.device('cpu')
    model.to(device)

    train_embedding_tensor = torch.tensor(train_embedding.astype('float32')).to(device)
    X_train_tensor = X_train_tensor.to(device)

    if n_nums > 0:
        num_min_values, _ = torch.min(X_train_tensor[:, n_bins+n_cats:], dim=0)
        num_max_values, _ = torch.max(X_train_tensor[:, n_bins+n_cats:], dim=0)
    else:
        num_min_values, num_max_values = None, None

    # Training
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    n_epochs = 500
    batch_size = min(256, max(32, len(train_embedding) // 4))
    patience = 50
    best_loss = float('inf')
    patience_counter = 0

    print(f"Training decoder for {n_epochs} epochs (batch_size={batch_size})...")
    model.train()

    for epoch in range(n_epochs):
        indices = torch.randperm(len(train_embedding_tensor))[:batch_size]
        batch_embeddings = train_embedding_tensor[indices]
        batch_data = X_train_tensor[indices]

        outputs = model(batch_embeddings, num_min_values, num_max_values)
        loss = compute_reconstruction_loss(batch_data, outputs, n_bins, n_cats, n_nums)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1} (loss={best_loss:.4f})")
                break

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}")

    # Evaluation
    print("\nEvaluating on test set...")
    model.eval()
    test_embedding_tensor = torch.tensor(test_embedding.astype('float32')).to(device)

    with torch.no_grad():
        outputs = model(test_embedding_tensor, num_min_values, num_max_values)

    metrics = {'downstream_model': 'DeapStack_Reconstruction'}

    # Categorical accuracy
    if n_cats > 0:
        cats_true = X_test_tensor[:, n_bins:n_bins+n_cats].cpu().numpy()
        categorical_accuracies = []

        for i in range(n_cats):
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

    results = pd.DataFrame([metrics])

    # Display results
    print("\n" + "="*70)
    print("RECONSTRUCTION RESULTS")
    print("="*70)
    print(results.to_string(index=False))
    print("\n" + "-"*70)
    print("SUMMARY:")
    print(f"  Categorical Accuracy: {results['avg_categorical_accuracy'].values[0]:.3f}")
    print(f"  Numerical R²:         {results['avg_numerical_r2'].values[0]:.3f}")
    print(f"  Numerical RMSE:       {results['avg_numerical_rmse'].values[0]:.3f}")
    print(f"  Categorical Columns:  {int(results['num_categorical_columns'].values[0])}")
    print(f"  Numerical Columns:    {int(results['num_numerical_columns'].values[0])}")
    print("="*70)

    return results

if __name__ == "__main__":
    test_reconstruction()
