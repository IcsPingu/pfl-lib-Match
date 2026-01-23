import time
import copy

# Correctly import the base class
from .serverbase import Server
from ..clients.clientavg import clientAVG # Adjusted import path

class FedAvg(Server):
    def __init__(self, args, times):
        # Initialize the base class
        super().__init__(args, times)

        # These arguments control the adaptation event
        self.prune_at_round = args.prune_at_round
        self.fast_pruning_amount = args.fast_pruning_amount
        self.slow_pruning_amount = args.slow_pruning_amount
        self.pruning_triggered = False

        # V V V ADD THIS MISSING LINE V V V
        # This function populates the self.train_slow_clients and self.send_slow_clients lists.
        # It MUST be called before set_clients.
        self.set_slow_clients()
        # ^ ^ ^ END OF MISSING LINE ^ ^ ^

        # Now this function will work correctly
        self.set_clients(clientAVG)
        
        # You can add the debug print here to be sure
        print(f"[DEBUG] After calling set_clients, server has {len(self.clients)} clients.")

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")
        self.Budget = []

    def count_params(self, model):
        """Counts the number of trainable parameters in a model."""
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.current_tr = i
            
            self.selected_clients = self.select_clients()
            self.send_models()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                num_params = self.count_params(self.global_model)
                print(f"Global Model Parameters: {num_params:,}")
                self.evaluate()

            if i == self.prune_at_round and not self.pruning_triggered:
                print(f"\n!!!! --- SERVER: INITIATING MODEL ADAPTATION AT ROUND {i} --- !!!!\n")
                for client in self.selected_clients:
                    if client.id in self.time_over:
                        print(f"Instructing slow client {client.id} to prune heavily ({self.slow_pruning_amount*100}%).")
                        client.prune_and_shrink_model(amount=self.slow_pruning_amount)
                    else:
                        print(f"Instructing fast client {client.id} to prune lightly ({self.fast_pruning_amount*100}%).")
                        client.prune_and_shrink_model(amount=self.fast_pruning_amount)
                self.pruning_triggered = True
            
            for client in self.selected_clients:
                client.train()
            
            self.receive_models()

            if self.current_tr == self.prune_at_round:
                self.update_global_model_architecture()

            self.aggregate_parameters()

            self.store_times() 

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        if self.rs_test_acc:
            print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        if len(self.Budget) > 1:
            print(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self.save_results()
        self.save_global_model()

    # We override the base class aggregate_parameters to handle different model sizes
    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.current_tr = i
            
            self.selected_clients = self.select_clients()
            self.send_models()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                num_params = self.count_params(self.global_model)
                print(f"Global Model Parameters: {num_params:,}")
                self.evaluate()

            if i == self.prune_at_round and not self.pruning_triggered:
                print(f"\n!!!! --- SERVER: INITIATING MODEL ADAPTATION AT ROUND {i} --- !!!!\n")
                for client in self.selected_clients:
                    if client.id in self.time_over:
                        print(f"Instructing slow client {client.id} to prune heavily ({self.slow_pruning_amount*100}%).")
                        client.prune_and_shrink_model(amount=self.slow_pruning_amount)
                    else:
                        print(f"Instructing fast client {client.id} to prune lightly ({self.fast_pruning_amount*100}%).")
                        client.prune_and_shrink_model(amount=self.fast_pruning_amount)
                self.pruning_triggered = True
            
            for client in self.selected_clients:
                client.train()
            
            self.receive_models()

            if self.current_tr == self.prune_at_round:
                self.update_global_model_architecture()

            self.aggregate_parameters()

            self.store_times() 

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        if self.rs_test_acc:
            print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        if len(self.Budget) > 1:
            print(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self.save_results()
        self.save_global_model()

    # We override the base class aggregate_parameters to handle different model sizes
    def aggregate_parameters(self):
        assert (len(self.uploaded_models) > 0)
        global_state_dict = self.global_model.state_dict()
        
        # Zero out the global model parameters before aggregation
        for key in global_state_dict:
            global_state_dict[key].zero_()

        # Loop through models, weights, and their pruning maps
        for client_weight, client_model, pruning_map in zip(self.uploaded_weights, self.uploaded_models, self.uploaded_maps):
            client_state_dict = client_model.state_dict()

            for key in global_state_dict:
                if key not in client_state_dict:
                    continue # This client's model is smaller and doesn't have this parameter

                # If the client was not pruned OR if shapes match, do a simple addition
                if pruning_map is None or global_state_dict[key].shape == client_state_dict[key].shape:
                    global_state_dict[key] += client_state_dict[key].to(self.device) * client_weight
                else:
                    # This is a small model, we need to use the map to aggregate
                    # The logic depends on the specific layer (key)
                    if 'conv1.0.weight' in key or 'conv1.0.bias' in key:
                        indices = pruning_map['conv1_filters']
                        global_state_dict[key][indices] += client_state_dict[key].to(self.device) * client_weight
                    
                    elif 'conv2.0.weight' in key:
                        # This layer is pruned on two dimensions
                        out_indices = pruning_map['conv2_filters']
                        in_indices = pruning_map['conv1_filters']
                        # Use torch.ix_ for multi-dimensional indexing
                        global_state_dict[key][np.ix_(out_indices, in_indices)] += client_state_dict[key].to(self.device) * client_weight

                    elif 'conv2.0.bias' in key:
                        indices = pruning_map['conv2_filters']
                        global_state_dict[key][indices] += client_state_dict[key].to(self.device) * client_weight

                    elif 'fc1.0.weight' in key:
                        # The input dimension is different, so we can't map.
                        # This layer was re-initialized on the client. We assume the global model was also
                        # re-initialized (which it is, when the head is rebuilt). So shapes should match.
                        # A more advanced technique would be needed if we wanted to preserve weights here.
                        # For simplicity, we only aggregate if shapes match, which they should for fc1.
                        if global_state_dict[key].shape == client_state_dict[key].shape:
                            global_state_dict[key] += client_state_dict[key].to(self.device) * client_weight

                    elif 'head.weight' in key:
                         if global_state_dict[key].shape == client_state_dict[key].shape:
                            global_state_dict[key] += client_state_dict[key].to(self.device) * client_weight
        
        self.global_model.load_state_dict(global_state_dict)

    # Helper to update global model architecture post-pruning
    def update_global_model_architecture(self):
        print("--- Server: Updating global model to largest (fast client) architecture. ---")
        for client in self.selected_clients:
            if client.id not in self.time_over:
                self.global_model = copy.deepcopy(client.model)
                print("--- Server: Global model architecture updated successfully. ---")
                return
        
        print("--- Server WARNING: All selected clients were slow. Using first available model as template. ---")
        if self.selected_clients:
            self.global_model = copy.deepcopy(self.selected_clients[0].model)