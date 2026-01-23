import torch 
import os
import numpy as np
import h5py
import copy
import time
import random
import torch.nn as nn

import sys
import pandas as pd
import collections

from utils.data_utils import read_client_data
from utils.dlg import DLG
from flcore.cluster.cka import CKA
from sklearn.cluster import SpectralClustering
from ..trainmodel.models import FedAvgCNN
from ..trainmodel.models import DropBlock

class Server(object):
    def __init__(self, args, times):
        # Set up the main attributes
        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.num_classes = args.num_classes
        self.global_rounds = args.global_rounds
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.global_model = copy.deepcopy(args.model)
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.num_join_clients = int(self.num_clients * self.join_ratio)
        self.current_num_join_clients = self.num_join_clients
        self.few_shot = args.few_shot
        self.algorithm = args.algorithm
        self.time_select = args.time_select
        self.goal = args.goal
        self.time_threthold = args.time_threthold
        self.save_folder_name = args.save_folder_name
        self.top_cnt = 100
        self.auto_break = args.auto_break

        self.clients = []
        self.selected_clients = []
        self.train_slow_clients = []
        self.send_slow_clients = []

        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []
        self.uploaded_maps = []

        self.rs_test_acc = []
        self.rs_test_auc = []
        self.rs_train_loss = []

        self.times = times
        self.eval_gap = args.eval_gap
        self.client_drop_rate = args.client_drop_rate
        self.train_slow_rate = args.train_slow_rate
        self.send_slow_rate = args.send_slow_rate

        self.dlg_eval = args.dlg_eval
        self.dlg_gap = args.dlg_gap
        self.batch_num_per_client = args.batch_num_per_client

        self.num_new_clients = args.num_new_clients
        self.new_clients = []
        self.eval_new_clients = False
        self.fine_tuning_epoch = args.fine_tuning_epochs


        #atributos novos
        self.clients_weigths = []
        self.current_round = -1
        self.type_select = args.type_select
        self.calculate = args.calculate
        self.times = {}
        self.time_over = {}
        self.num_clusters = args.num_clusters
        self.current_tr = 0
        self.time_limit = 0
        self.copied_models = {}
        self.entry_query = {}
        self.used_client = []
    def set_clients(self, clientObj):
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=train_slow, 
                            send_slow=send_slow)
            self.clients.append(client)
        print(f"[DEBUG] set_clients has finished. Total clients in self.clients: {len(self.clients)}")
    
    def see_clients_reversed(self, clientObj):
            for i, train_slow, send_slow in zip(reversed(range(self.num_clients)), reversed(self.train_slow_clients), reversed(self.send_slow_clients)): 
                client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=train_slow, 
                            send_slow=send_slow)
                self.clients.append(client)



    # random select slow clients
    def select_slow_clients(self, slow_rate):
        slow_clients = [False for i in range(self.num_clients)]
        idx = [i for i in range(self.num_clients)]
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True

        return slow_clients

    def set_slow_clients(self):
        self.train_slow_clients = self.select_slow_clients(
            self.train_slow_rate)
        self.send_slow_clients = self.select_slow_clients(
            self.send_slow_rate)

    def select_clients(self):
        if self.type_select == "RND":
            selected_clients = self.select_random()
        elif self.type_select == "Data": 
            selected_clients = self.select_datasize()
        elif self.type_select == "Prob":
            selected_clients = self.select_data_prob()
        return selected_clients

    def select_random (self):
        if self.random_join_ratio:
            self.current_num_join_clients = np.random.choice(range(self.num_join_clients, self.num_clients+1), 1, replace=False)[0]
        else:
            if self.current_tr == 1:
                self.current_num_join_clients = int(self.num_clients * 1)
            else:
                self.current_num_join_clients = self.num_join_clients
            #seleção de clientes random sendo feita aq       
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))
        return selected_clients

    def select_datasize(self):
        #Seleciona os clientes base no tamanho de seus datasets
        num_select_size = round(len(self.clients) * self.join_ratio)
        
        #using numpy to get a touch on how the sort is doing
        #putting the dataset as numpy array
        dataset_sizes = np.array([client.train_samples for client in self.clients])
        sorted_indices = np.argsort(-dataset_sizes)  # Negative sign for descending order
        #sorting based on the clients samples 
        sort_size = [self.clients[i] for i in sorted_indices]

        clients_select_size = sort_size[:num_select_size]
        print(f"selecionados: {[client.id for client in clients_select_size]}")
        print(f"tamanho dataset: {[client.train_samples for client in clients_select_size]}")
        
        return clients_select_size

    def select_data_prob(self):
        #select clients probabilistic based on the dataset size
        #selecting number of clients
        num_select_size = round(len(self.clients) * self.join_ratio)
       
        #using numpy to get a touch on how the sort is doing
        #putting the dataset as numpy array
        dataset_sizes = np.array([client.train_samples for client in self.clients])
        
        #making the probabilities based on each client size
        probs = dataset_sizes/sum(dataset_sizes)
        
        #select clients based on the percentage they have of being chosen
        selected_indices = np.random.choice(len(self.clients), size=num_select_size, replace=False, p=probs)
        selected_clients = [self.clients[i] for i in selected_indices]

        print(f"selecionados: {[client.id for client in selected_clients]}")
        print(f"tamanho dataset: {[client.train_samples for client in selected_clients]}")

        return selected_clients
    
    def select_calculate(self):
        if self.calculate == "CKA":
            selected_calculate = self.calculate_CKA()
        elif self.calculate == "Layer":
            selected_calculate = self.calculate_Similayer()         
        return selected_calculate 
   
    def calculate_CKA(self):
        weights_client = []

        for model in self.uploaded_models:
            weights = [param.data for param in model.parameters()]
            flattened_weights = torch.cat([w.view(-1) for w in weights])
            weights_client.append(flattened_weights)

        X = weights_client

        cka_calc = CKA(self.device)
        row_indices, col_indices = np.triu_indices(len(X)) 
        matriz_simil_cka = np.zeros((len(X), len(X)))

        for i, j in zip(row_indices, col_indices):
            X_i = X[i].reshape(-1, 1)    
            X_j = X[j].reshape(-1, 1)
            simil_cka = cka_calc.linear_CKA(X_i, X_j)
            
            # Preenche a matriz simétrica com os valores
            matriz_simil_cka[i, j] = simil_cka
            matriz_simil_cka[j, i] = simil_cka

        return matriz_simil_cka
    
    def set_clients_cluster(self):
        '''Cria um dicionario com clusters e clientes'''
        clients_cluster = {chave: [] for chave in self.labels}
        labels = list(set(self.labels))
        #criação do dicionário de clusteres 
        for label in labels:
            for client in self.selected_clients:
                if client.cluster == label:
                    clients_cluster[label].extend([client])
        
        self.clients_cluster = clients_cluster
    
    def cluster_cka(self):
        '''Realiza a clusterização do cka'''

        matriz_similaridade_cka = self.calculate_CKA()
        
        cka_cluster = SpectralClustering(n_clusters = self.num_clusters, affinity='precomputed')
        self.labels = cka_cluster.fit_predict(matriz_similaridade_cka)

        for client, label in zip(self.selected_clients, self.labels):
            client.cluster = label
        self.set_clients_cluster()

        return self.set_clients_cluster

    def calculate_Similayer(self):
        all_weights = {}
    
        for idx, model in enumerate(self.uploaded_models):
            model_weights = {}
            
            # Iterate over each parameter of the current model
            for name, param in model.named_parameters():
                if 'weight' in name:
                    model_weights[name] = param.data.view(-1)  # Flatten the weight tensor
                    all_weights.append(model_weights)
                elif 'bias' in name:
                    model_weights[name] = param.data.view(-1)  # Flatten the bias tensor
                    all_weights.append(model_weights)
        # Store the weights of the current model in a dictionary
        model_names = [f"model_{i + 1}" for i in range(len(self.uploaded_models))]
        cka_calc = CKA(self.device)
        row_indices, col_indices = np.triu_indices(len(all_weights)) 
        matriz_simil_cka = np.zeros((len(all_weights), len(all_weights)))


    def store_times(self):
        # Calculate the cost for the just-completed round for each client
        current_round_costs = []
        for client in self.selected_clients:
            # Important: Reset round-specific cost before calculation
            client.round_cost = 0 
            if client.train_time_cost['num_rounds'] > 0:
                # Calculate average cost per round so far
                avg_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds']
                client.round_cost = avg_cost # A simple approximation
                current_round_costs.append(client.round_cost)

        # Set the time limit based on the median of the current round's costs
        if current_round_costs:
            self.time_limit = np.median(current_round_costs) * 1.5 # e.g., 50% above the median
        else:
            self.time_limit = 1000 # High fallback

        # Now, identify and log the stragglers for this round
        self.time_over = {} 
        print(f"Time limit for round {self.current_tr} set to: {self.time_limit:.4f}s")
        for client in self.selected_clients:
            if client.round_cost > self.time_limit:
                self.time_over[client.id] = {'cost': client.round_cost}
                print(f"Client {client.id} exceeded time limit ({client.round_cost:.4f}s)")

    def send_models(self):
        assert (len(self.clients) > 0)
        for client in self.clients:
            start_time = time.time() # This is correct

            if self.current_tr > 2 and client.id in self.copied_models:
                client.set_parameters(self.copied_models[client.id])
            else:
                client.set_parameters(self.global_model)
            
            client.send_time_cost['num_rounds'] += 1 
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        assert (len(self.selected_clients) > 0)

        active_clients = random.sample(
            self.selected_clients, int((1-self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        self.uploaded_models = []
        self.uploaded_maps = [] # <-- ADD THIS NEW LIST
        tot_samples = 0
        for client in active_clients:
            try:
                client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                        client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.model)
                self.uploaded_models.append(client.model)
                self.uploaded_maps.append(client.pruning_map) # <-- COLLECT THE MAP
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        """
        Simple, clean aggregation, since all received models are full-size.
        """
        assert (len(self.uploaded_models) > 0)

        # Zero out the global model
        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()
            
        # Add each client's contribution
        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

    def add_parameters(self, w, client_model):
        """
        Helper for simple aggregation.
        """
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            server_param.data += client_param.data.clone() * w

    def save_global_model(self):
        model_path = os.path.join("models", self.dataset)
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        torch.save(self.global_model, model_path)

    def load_model(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        assert (os.path.exists(model_path))
        self.global_model = torch.load(model_path)

    def model_exists(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        return os.path.exists(model_path)
        
    def save_results(self):
        algo = self.dataset + "_" + self.algorithm
        self.times = {}
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        if (len(self.rs_test_acc)):
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("File path: " + file_path)

            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                hf.create_dataset('rs_test_auc', data=self.rs_test_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)

    def save_item(self, item, item_name):
        if not os.path.exists(self.save_folder_name):
            os.makedirs(self.save_folder_name)
        torch.save(item, os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def load_item(self, item_name):
        return torch.load(os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def test_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            self.fine_tuning_new_clients()
            return self.test_metrics_new_clients()
        
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.clients]

        return ids, num_samples, tot_correct, tot_auc

    def train_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            return [0], [1], [0]
        
        num_samples = []
        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            num_samples.append(ns)
            losses.append(cl*1.0)

        ids = [c.id for c in self.clients]

        return ids, num_samples, losses

    # evaluate selected clients
    def evaluate(self, acc=None, loss=None):
        stats = self.test_metrics()
        stats_train = self.train_metrics()

        test_acc = sum(stats[2])*1.0 / sum(stats[1])
        test_auc = sum(stats[3])*1.0 / sum(stats[1])
        train_loss = sum(stats_train[2])*1.0 / sum(stats_train[1])
        accs = [a / n for a, n in zip(stats[2], stats[1])]
        aucs = [a / n for a, n in zip(stats[3], stats[1])]
        
        if acc == None:
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(test_acc)
        
        if loss == None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)

        print("Averaged Train Loss: {:.4f}".format(train_loss))
        print("Averaged Test Accuracy: {:.4f}".format(test_acc))
        print("Averaged Test AUC: {:.4f}".format(test_auc))
        # self.print_(test_acc, train_acc, train_loss)
        print("Std Test Accuracy: {:.4f}".format(np.std(accs)))
        print("Std Test AUC: {:.4f}".format(np.std(aucs)))

    def print_(self, test_acc, test_auc, train_loss):
        print("Average Test Accuracy: {:.4f}".format(test_acc))
        print("Average Test AUC: {:.4f}".format(test_auc))
        print("Average Train Loss: {:.4f}".format(train_loss))

    def check_done(self, acc_lss, top_cnt=None, div_value=None):
        for acc_ls in acc_lss:
            if top_cnt is not None and div_value is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_top and find_div:
                    pass
                else:
                    return False
            elif top_cnt is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                if find_top:
                    pass
                else:
                    return False
            elif div_value is not None:
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_div:
                    pass
                else:
                    return False
            else:
                raise NotImplementedError
        return True

    def call_dlg(self, R):
        # items = []
        cnt = 0
        psnr_val = 0
        for cid, client_model in zip(self.uploaded_ids, self.uploaded_models):
            client_model.eval()
            origin_grad = []
            for gp, pp in zip(self.global_model.parameters(), client_model.parameters()):
                origin_grad.append(gp.data - pp.data)

            target_inputs = []
            trainloader = self.clients[cid].load_train_data()
            with torch.no_grad():
                for i, (x, y) in enumerate(trainloader):
                    if i >= self.batch_num_per_client:
                        break

                    if type(x) == type([]):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)
                    output = client_model(x)
                    target_inputs.append((x, output))

            d = DLG(client_model, origin_grad, target_inputs)
            if d is not None:
                psnr_val += d
                cnt += 1
            
            # items.append((client_model, origin_grad, target_inputs))
                
        if cnt > 0:
            print('PSNR value is {:.2f} dB'.format(psnr_val / cnt))
        else:
            print('PSNR error')

        # self.save_item(items, f'DLG_{R}')

    def set_new_clients(self, clientObj):
        for i in range(self.num_clients, self.num_clients + self.num_new_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=False, 
                            send_slow=False)
            self.new_clients.append(client)

    # fine-tuning on new clients
    def fine_tuning_new_clients(self):
        for client in self.new_clients:
            client.set_parameters(self.global_model)
            opt = torch.optim.SGD(client.model.parameters(), lr=self.learning_rate)
            CEloss = torch.nn.CrossEntropyLoss()
            trainloader = client.load_train_data()
            client.model.train()
            for e in range(self.fine_tuning_epoch_new):
                for i, (x, y) in enumerate(trainloader):
                    if type(x) == type([]):
                        x[0] = x[0].to(client.device)
                    else:
                        x = x.to(client.device)
                    y = y.to(client.device)
                    output = client.model(x)
                    loss = CEloss(output, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    # evaluating on new clients
    def test_metrics_new_clients(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.new_clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.new_clients]

        return ids, num_samples, tot_correct, tot_auc
