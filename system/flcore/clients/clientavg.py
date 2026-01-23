# In flcore/clients/clientavg.py

import torch
import torch.nn as nn
import numpy as np
import time
import copy
from .clientbase import Client

# Make sure you can import your model and the pruning utils
from flcore.trainmodel.models import FedAvgCNN, BaseHeadSplit
from utils.pruning import apply_structured_pruning, remove_pruning_masks, shrink_and_rebuild_model

class clientAVG(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.pruning_map = None

    def train(self):
        trainloader = self.load_train_data()
        self.model.train()
        
        start_time = time.time()
        max_local_epochs = self.local_epochs
        
        time_data_loading, time_computation, time_sleep = 0, 0, 0
        
        t0 = time.time()
        for epoch in range(max_local_epochs):
            for i, (x, y) in enumerate(trainloader):
                t1 = time.time()
                time_data_loading += (t1 - t0)

                x, y = x.to(self.device), y.to(self.device)

                if self.train_slow:
                    t_sleep_start = time.time()
                    time.sleep(0.1 * np.abs(np.random.rand()))
                    time_sleep += (time.time() - t_sleep_start)

                t2 = time.time()
                output = self.model(x)
                loss = self.loss(output, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                t3 = time.time()
                time_computation += (t3 - t2)
                
                t0 = time.time()

        this_round_cost = time.time() - start_time
        
        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += this_round_cost

        if self.id == 0 and this_round_cost > 0:
            print(f"\n--- Client 0 Profiling for Round ---")
            print(f"Total Time for this round: {this_round_cost:.4f}s")
            print(f"  - Data Loading & Transfer: {time_data_loading:.4f}s ({(time_data_loading/this_round_cost)*100:.1f}%)")
            print(f"  - Model Computation (Fwd/Bwd Pass): {time_computation:.4f}s ({(time_computation/this_round_cost)*100:.1f}%)")
            if self.train_slow:
                print(f"  - Artificial Delay (sleep): {time_sleep:.4f}s ({(time_sleep/this_round_cost)*100:.1f}%)")
            print("------------------------------------")

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

    def prune_and_shrink_model(self, amount):
        print(f"\n--- Client {self.id}: Starting Pruning Workflow with amount={amount} ---")
        
        cnn_model = self.model.base
        
        # Step 1: Apply pruning masks and make them permanent
        apply_structured_pruning(cnn_model, amount)
        remove_pruning_masks(cnn_model)
        
        # Step 2: Physically shrink the base of the model and get the pruning map
        self.model.base, self.pruning_map = shrink_and_rebuild_model(cnn_model)
        
        # Step 3: Rebuild the head layer to match the new output of the base
        print(f"--- Client {self.id}: Rebuilding the classification head. ---")
        new_head_in_features = self.model.base.fc1[0].out_features
        old_head_out_features = self.model.head.out_features
        new_head = nn.Linear(new_head_in_features, old_head_out_features)
        self.model.head = new_head.to(self.device)

        # Step 4: Re-initialize the optimizer with all parameters from the new, smaller model
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        
        print(f"--- Client {self.id}: Model Shrunk. Optimizer reset. ---")

    def get_model_for_server(self):
        """
        Prepares the model to be sent to the server.
        If the model is pruned, it places its weights into a full-size template.
        """
        if self.pruning_map is None:
            return self.model

        print(f"--- Client {self.id}: Reconstructing full-size model for server. ---")
        
        # 1. Create a new, full-size base model instance
        full_size_base = FedAvgCNN(in_features=1, num_classes=self.num_classes, dim=1024).to(self.device)
        full_state_dict = full_size_base.state_dict()
        shrunk_state_dict = self.model.base.state_dict()
        p_map = self.pruning_map
        
        # 2. Use the map to copy weights from the shrunk model to the full-size model
        # Conv1
        full_state_dict['conv1.0.weight'][p_map['conv1_filters'], :, :, :] = shrunk_state_dict['conv1.0.weight']
        full_state_dict['conv1.0.bias'][p_map['conv1_filters']] = shrunk_state_dict['conv1.0.bias']
        
        # Conv2
        full_state_dict['conv2.0.weight'].data[np.ix_(p_map['conv2_filters'], p_map['conv1_filters'])] = shrunk_state_dict['conv2.0.weight'].data
        full_state_dict['conv2.0.bias'][p_map['conv2_filters']] = shrunk_state_dict['conv2.0.bias']

        # FC1 - this layer was re-initialized, so we copy its (smaller) weights
        # into the correct slot of the full-size template.
        full_state_dict['fc1.0.weight'][p_map['fc1_neurons'], :] = shrunk_state_dict['fc1.0.weight']
        full_state_dict['fc1.0.bias'][p_map['fc1_neurons']] = shrunk_state_dict['fc1.0.bias']
        
        full_size_base.load_state_dict(full_state_dict)
        
        # 3. Create a full model object (base + head) with the reconstructed base
        full_model = BaseHeadSplit(full_size_base, self.model.head)
        
        return full_model