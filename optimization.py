import numpy as np
import tensorflow as tf
from tensorflow import keras
import copy
from complexity_counts import count, cycles

class WeightOptimizer:
    def __init__(self, model):
        self.original_model = model
        self.optimized_models = {}
        
    def binary_weight_transform(self, weights):
        """Apply SIGN function to convert weights to binary"""

        scaling_factor = np.mean(np.abs(weights))
        binary_weights = np.sign(weights)
        binary_weights[binary_weights == 0] = 1
        return binary_weights * scaling_factor
    
    def approximate_weight_transform(self, weights, n=1, rounding='round'):
        """Greedy signed power-of-two decomposition: w ~ sum_i s_i * 2^a_i."""
        rnd = np.round if rounding == 'round' else np.floor
        approx = np.zeros_like(weights)
        r = weights.astype(np.float64).copy()
        for _ in range(n):
            mag = np.abs(r)
            nz = mag > 1e-12
            a = np.zeros_like(r)
            a[nz] = rnd(np.log2(mag[nz]))
            term = np.where(nz, np.sign(r) * 2.0 ** a, 0.0)
            approx += term
            r -= term
        return approx.astype(weights.dtype)

    def create_binary_model(self):
        """Create model with binary weights using per-filter scaling"""
        binary_model = keras.models.clone_model(self.original_model)
        binary_model.set_weights(self.original_model.get_weights())
        
        conv_layer_index = 0

        for layer in binary_model.layers:

            # 1. Skip Dense layers completely
            if isinstance(layer, keras.layers.Dense):
                continue

            # 2. Skip the FIRST Conv1D layer (paper requirement)
            if isinstance(layer, keras.layers.Conv1D):

                if conv_layer_index < 2:
                    conv_layer_index += 1
                    continue
                conv_layer_index += 1

                weights = layer.get_weights()
                if len(weights) == 0:
                    continue

                kernel = weights[0]  # shape = (kernel_size, input_channels, output_channels)

                # 3. SIGN binarization
                binary_kernel_base = np.sign(kernel)
                binary_kernel_base[binary_kernel_base == 0] = 1

                # 4. Correct per-filter scaling (paper method)
                #    mean(|kernel|) over kernel_size + input_channels
                scaling = np.mean(np.abs(kernel), axis=(0, 1))  # shape (output_channels,)

                # reshape scaling so it multiplies each filter correctly
                binary_kernel = binary_kernel_base * scaling.reshape(1, 1, -1)

                # 5. Set binary weights back
                weights[0] = binary_kernel
                layer.set_weights(weights)

        self.optimized_models['binary'] = binary_model
        return binary_model


    def create_approximate_model(self, n=1, rounding='round'):
        """Create model with approximate weights"""
        approx_model = keras.models.clone_model(self.original_model)
        approx_model.set_weights(self.original_model.get_weights())
        for layer in approx_model.layers:
            if isinstance(layer, (keras.layers.Conv1D, keras.layers.Dense)):
                weights = layer.get_weights()
                if len(weights) > 0:
                    weights[0] = self.approximate_weight_transform(weights[0], n=n, rounding=rounding)
                    layer.set_weights(weights)
        suffix = '' if rounding == 'round' else '_floor'
        self.optimized_models[f'approx_n{n}{suffix}'] = approx_model
        return approx_model

    def count_operations(self, model, variant_type='original'):
        """End-to-end operation count for one beat through the feature extractor
        (conv1-3 + dense128; softmax excluded). Includes MAC additions and
        ReLU/pool comparisons. Rules are documented in complexity_counts.py."""
        return count(variant_type)

    def _is_power_of_2_weights(self, weights):
        """Check if weights are power of 2 based"""
        non_zero = weights[weights != 0]
        if len(non_zero) == 0:
            return False
        log2_vals = np.log2(np.abs(non_zero))
        return np.allclose(log2_vals, log2_vals.astype(int), atol=0.01)
    
    def _estimate_n_from_weights(self, weights):
        """Estimate n parameter from approximate weights"""
        return 1
    
    def calculate_cpu_cycles(self, operations):
        """Cycle model used in the paper: multiplication = 3 cycles,
        addition/subtraction, bit shift, comparison = 1 cycle."""
        return cycles(operations)

    def calculate_memory_footprint(self, model, variant_type='original'):
        total_bytes = 0
        conv_layer_index = 0  # tracks Conv1D layers only, matching create_binary_model

        for layer in model.layers:
            weights = layer.get_weights()
            if not weights:
                continue

            layer_params = sum(np.prod(w.shape) for w in weights)

            if variant_type == 'binary':
                if isinstance(layer, tf.keras.layers.Conv1D):
                    if conv_layer_index < 2:          # first two Conv1D: untouched
                        total_bytes += layer_params * 4
                        conv_layer_index += 1
                        continue
                    conv_layer_index += 1             # third Conv1D onwards: binarized
                    kernel_params = np.prod(layer.get_weights()[0].shape)
                    n_filters = layer.get_weights()[0].shape[-1]
                    binary_bytes = kernel_params / 8
                    scale_bytes  = n_filters * 4
                    bias_bytes   = n_filters * 4
                    total_bytes += binary_bytes + scale_bytes + bias_bytes
                else:                                 # Dense, Flatten, BN etc: float32
                    total_bytes += layer_params * 4

            elif 'approx' in variant_type:
                n = int(variant_type.split('n')[-1]) if 'n' in variant_type else 1
                if isinstance(layer, tf.keras.layers.Conv1D):
                    if conv_layer_index < 2:
                        total_bytes += layer_params * 4
                        conv_layer_index += 1
                        continue
                    conv_layer_index += 1
                    kernel_params = np.prod(layer.get_weights()[0].shape)
                    n_filters = layer.get_weights()[0].shape[-1]
                    approx_bytes = (kernel_params * n) / 8
                    scale_bytes  = n_filters * 4
                    bias_bytes   = n_filters * 4
                    total_bytes += approx_bytes + scale_bytes + bias_bytes
                else:
                    total_bytes += layer_params * 4

            else:
                total_bytes += layer_params * 4

        return total_bytes
    
    def evaluate_all_variants(self, X_test, y_test):
        """Evaluate all weight variants"""
        results = {}
        
        print("Evaluating original model...")
        original_pred = self.original_model.predict(X_test, verbose=0)
        original_acc = np.mean(np.argmax(original_pred, axis=1) == y_test)
        original_ops = self.count_operations(self.original_model, variant_type='original')
        original_cycles = self.calculate_cpu_cycles(original_ops)
        original_memory = self.calculate_memory_footprint(self.original_model, variant_type='original')
        results['original'] = {
            'accuracy': original_acc,
            'operations': original_ops,
            'cpu_cycles': original_cycles,
            'memory_bytes': original_memory
        }
        
        print("Creating and evaluating binary model...")
        binary_model = self.create_binary_model()
        binary_pred = binary_model.predict(X_test, verbose=0)
        binary_acc = np.mean(np.argmax(binary_pred, axis=1) == y_test)
        binary_ops = self.count_operations(binary_model, variant_type='binary')
        binary_cycles = self.calculate_cpu_cycles(binary_ops)
        binary_memory = self.calculate_memory_footprint(binary_model, variant_type='binary')
        
        results['binary'] = {
            'accuracy': binary_acc,
            'operations': binary_ops,
            'cpu_cycles': binary_cycles,
            'memory_bytes' : binary_memory
        }
        for rounding in ['round']:
            for n in [1, 2, 3]:
                print(f"Creating and evaluating approximate model (n={n}, {rounding})...")
                approx_model = self.create_approximate_model(n=n, rounding=rounding)
                approx_pred = approx_model.predict(X_test, verbose=0)
                approx_acc = np.mean(np.argmax(approx_pred, axis=1) == y_test)
                cost_key = f'approx_n{n}'                      # same cost for round and floor
                variant_name = cost_key + ('' if rounding == 'round' else '_floor')
                approx_ops = self.count_operations(approx_model, variant_type=cost_key)
                approx_cycles = self.calculate_cpu_cycles(approx_ops)
                approx_memory = self.calculate_memory_footprint(approx_model, variant_type=cost_key)
                results[variant_name] = {
                    'accuracy': approx_acc,
                    'operations': approx_ops,
                    'cpu_cycles': approx_cycles,
                    'memory_bytes': approx_memory
                }
        return results