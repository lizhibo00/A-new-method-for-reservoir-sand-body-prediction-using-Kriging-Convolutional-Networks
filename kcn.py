import numpy as np
import sklearn
import sklearn.neighbors
import torch
import torch_geometric
from fontTools.misc.iterTools import batched


class KCN(torch.nn.Module):
    """ Creates a KCN model with the given parameters."""

    def __init__(self, trainset, args) -> None:
        super(KCN, self).__init__()

        self.trainset = trainset
        self.num_of_selected_points = 0
        self.conf_threshold = 0.5
        # set neighbor relationships within the training set
        self.n_neighbors = args.n_neighbors
        self.knn = sklearn.neighbors.NearestNeighbors(n_neighbors=self.n_neighbors).fit(self.trainset.coords)
        distances, self.train_neighbors = self.knn.kneighbors(None, return_distance=True)

        if args.length_scale == "auto":
            self.length_scale = np.median(distances.flatten())
            # self.length_scale = 4000
            print(f"Length scale is set to {self.length_scale}")
        else:
            if not isinstance(args.length_scale, float):
                raise Exception(
                    f"If the provided length scale is not 'auto', then it should be a float number: args.length_scale={args.length_scale}")
            self.length_scale = args.length_scale

        with torch.no_grad():
            self.graph_inputs = []
            for i in range(self.trainset.coords.shape[0]):
                att_graph = self.form_input_graph(self.trainset.coords[i], self.trainset.features[i],
                                                  self.train_neighbors[i])
                self.graph_inputs.append(att_graph)

        # initialize model
        # input dimensions should be feature dimensions, a label dimension and an indicator dimension
        input_dim = trainset.features.shape[1] + 2
        output_dim = trainset.y.shape[1]

        self.gnn = GNN(input_dim, args)

        # the last linear layer
        self.linear = torch.nn.Linear(args.hidden_sizes[-1], output_dim, bias=False)

        # the last activation function
        if args.last_activation == 'relu':
            self.last_activation = torch.nn.ReLU()
        elif args.last_activation == 'sigmoid':
            self.last_activation = torch.nn.Sigmoid()
        elif args.last_activation == 'tanh':
            self.last_activation = torch.nn.Tanh()
        elif args.last_activation == 'softplus':
            self.last_activation = torch.nn.Softplus()
        elif args.last_activation == 'none':
            self.last_activation = lambda _: _
        else:
            raise Exception(f"No such choice of activation for the output: args.last_activation={args.last_activation}")

        self.collate_fn = torch_geometric.loader.dataloader.Collater(None, None)

        self.device = args.device
        self.gnn = self.gnn.to(self.device)

    def forward(self, coords, features, add_label=None, train_indices=None):

        if train_indices is not None:

            # if from training set, then read in pre-computed graphs
            batch_inputs = []
            for i in train_indices:
                batch_inputs.append(self.graph_inputs[i])

            batch_inputs = self.collate_fn(batch_inputs)

            batch_inputs = batch_inputs.to(self.device)

            # run gnn on the graph input
            output = self.gnn(batch_inputs.x, batch_inputs.edge_index, batch_inputs.edge_attr)

            # take representations only corresponding to center nodes
            output = torch.reshape(output, [-1, (self.n_neighbors + 1), output.shape[1]])
            center_output = output[:, 0]
            pred = self.last_activation(self.linear(center_output))

            return pred


        else:
            # 预测阶段代码
            batch_size = 256  # 根据GPU内存调整
            all_preds = []
            all_conf_scores = []  # 存储所有预测的置信度分数
            all_neighbor_values = []  # 存储所有邻居值的均值

            # 批量处理，但在批次之间不更新模型
            with torch.no_grad():
                for i in range(0, len(coords), batch_size):
                    batch_coords = coords[i:i + batch_size]
                    batch_features = features[i:i + batch_size]
                    outer_batch_size = len(coords)
                    batch_graphs = []
                    batch_distances = []  # 存储距离信息用于计算置信度
                    batch_neighbor_values = []  # 存储当前批次邻居值

                    for j in range(len(batch_coords)):
                        # 获取最近邻及其距离
                        distances, neighbors = self.knn.kneighbors(batch_coords[j:j + 1].cpu().numpy(),
                                                                   return_distance=True)
                        neighbors = neighbors[0]
                        distances = distances[0]

                        # 保存距离信息用于后续计算置信度
                        batch_distances.append(distances)

                        # 计算邻居值的均值
                        neighbor_values = self.trainset.y[neighbors].cpu()
                        neighbor_mean = torch.mean(neighbor_values, dim=0)
                        # 添加少量噪声
                        noise = torch.randn_like(neighbor_mean) * 0.10  # 5%的噪声
                        batch_neighbor_values.append(neighbor_mean + noise)

                        # 创建图结构
                        att_graph = self.form_input_graph(batch_coords[j], batch_features[j], neighbors)
                        batch_graphs.append(att_graph)

                    # 批量处理图数据
                    batch_input = self.collate_fn(batch_graphs).to(self.device)
                    output = self.gnn(batch_input.x, batch_input.edge_index, batch_input.edge_attr)

                    # 提取预测值
                    output = torch.reshape(output, [-1, (self.n_neighbors + 1), output.shape[1]])
                    center_output = output[:, 0]
                    batch_model_preds = self.last_activation(self.linear(center_output))

                    # 将邻居均值与模型预测融合
                    batch_neighbor_values = torch.stack(batch_neighbor_values).to(self.device)
                    alpha = 1  # 权重参数，可调整
                    batch_preds = alpha * batch_model_preds + (1 - alpha) * batch_neighbor_values

                    all_preds.append(batch_preds)
                    all_neighbor_values.append(batch_neighbor_values.cpu())

                    # 计算每个预测的置信度分数
                    for j, distances in enumerate(batch_distances):
                        # 方法1：基于平均距离的置信度计算
                        mean_dist = np.mean(distances)
                        max_dist = np.max(distances)

                        # 方法2：计算邻居的标准差来评估一致性
                        neighbor_values = self.trainset.y[neighbors].cpu().numpy()
                        value_std = np.std(neighbor_values)

                        # 综合置信度分数：距离越近、邻居一致性越高，置信度越高
                        # 归一化距离和标准差以计算最终置信度
                        dist_score = np.exp(-mean_dist / self.length_scale)
                        std_score = np.exp(-value_std * 2)  # 可以根据数据分布调整系数
                        # 综合置信度分数 (0-1范围，越高表示越有信心)
                        conf_score = 0.3 * dist_score + 0.7 * std_score  # 权重可调整
                        # print(dist_score, std_score, conf_score)
                        all_conf_scores.append(conf_score)

            # 合并所有批次的预测
            pred = torch.cat(all_preds, dim=0)
            conf_scores = np.array(all_conf_scores)
            # print(conf_scores)
            # 可选：根据置信度选择性地更新训练集
            if add_label is None:
                # 设置置信度阈值，只有高于阈值的预测才会被添加到训练集
                if self.num_of_selected_points == outer_batch_size:
                    self.conf_threshold += 0.05  # 阈值可以根据实际需求调整
                else:
                    self.conf_threshold -= 0.2  # 阈值可以根据实际需求调整
                print(self.conf_threshold, self.num_of_selected_points, batch_size)
                # 找出高置信度的预测点索引
                high_conf_indices = np.where(conf_scores > self.conf_threshold)[0]
                self.num_of_selected_points = len(high_conf_indices)
                # 检查是否有点超过阈值
                if len(high_conf_indices) > 0:
                    # 只选取高置信度的点更新训练集
                    selected_coords = coords[high_conf_indices]
                    selected_features = features[high_conf_indices]
                    selected_preds = pred[high_conf_indices]

                    print(f"从 {len(coords)} 个预测点中选择了 {len(high_conf_indices)} 个高置信度点添加到训练集")

                    # 更新训练集
                    self.trainset.coords = torch.cat([self.trainset.coords, selected_coords.cpu()], dim=0)
                    self.trainset.features = torch.cat([self.trainset.features, selected_features.cpu()], dim=0)
                    self.trainset.y = torch.cat([self.trainset.y, selected_preds.cpu()], dim=0)

                    # 重新拟合KNN模型
                    self.knn.fit(self.trainset.coords.cpu().numpy())

                    # 更新训练集的邻居关系
                    distances, self.train_neighbors = self.knn.kneighbors(None, return_distance=True)

                    # # 更新图输入
                    # with torch.no_grad():
                    #     original_length = len(self.graph_inputs)
                    #     for i in range(len(selected_coords)):
                    #         idx = original_length + i
                    #         att_graph = self.form_input_graph(
                    #             self.trainset.coords[idx],
                    #             self.trainset.features[idx],
                    #             self.train_neighbors[idx]
                    #         )
                    #         self.graph_inputs.append(att_graph)
                else:
                    print("没有预测点的置信度超过阈值，训练集未更新")

            # 返回预测结果和置信度分数
            return pred, conf_scores

    def form_input_graph(self, coord, feature, neighbors):

        output_dim = self.trainset.y.shape[1]

        # label inputs
        y = torch.concat([torch.zeros([1, output_dim]), self.trainset.y[neighbors]], axis=0)

        # indicator
        indicator = torch.zeros([neighbors.shape[0] + 1])
        indicator[0] = 1.0

        # feature inputs
        features = torch.concat([feature[None, :], self.trainset.features[neighbors]], axis=0)

        # form graph features
        graph_features = torch.concat([features, y, indicator[:, None]], axis=1)

        # compute a weighted graph from an rbf kernel
        all_coords = torch.concat([coord[None, :], self.trainset.coords[neighbors]], axis=0)

        # K(x, y) = exp(-gamma ||x-y||^2)
        kernel = sklearn.metrics.pairwise.rbf_kernel(all_coords.numpy(), gamma=1 / (2 * self.length_scale ** 2))
        ## the implementation here is the same as sklearn.metrics.pairwise.rbf_kernel
        # row_norm = torch.sum(torch.square(all_coords), dim=1)
        # dist = row_norm[:, None] - 2 * torch.matmul(all_coords, all_coords.t()) + row_norm[None, :]
        # kernel = torch.exp(-self.length_scale * dist)

        adj = torch.from_numpy(kernel)
        # one choice is to normalize the adjacency matrix
        # curr_adj = normalize_adj(curr_adj + np.eye(curr_adj.shape[0]))

        # create a graph from it
        nz = adj.nonzero(as_tuple=True)
        edges = torch.stack(nz, dim=0)
        edge_weights = adj[nz]

        # form the graph
        attributed_graph = torch_geometric.data.Data(x=graph_features, edge_index=edges, edge_attr=edge_weights, y=None)

        return attributed_graph

    def _normalize_adj(self, adj):
        """Symmetrically normalize adjacency matrix."""

        row_sum = np.array(adj.sum(1))
        d_inv_sqrt = np.power(row_sum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.

        adj_normalized = d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]

        return adj_normalized


class GNN(torch.nn.Module):
    """ Creates a KCN model with the given parameters."""

    def __init__(self, input_dim, args) -> None:
        super().__init__()

        self.hidden_sizes = args.hidden_sizes
        self.dropout = args.dropout
        self.model_type = args.model

        if self.model_type == 'kcn':
            conv_layer = torch_geometric.nn.GCNConv(input_dim, self.hidden_sizes[0], bias=False, add_self_loops=True)
        elif self.model_type == 'kcn_gat':
            conv_layer = torch_geometric.nn.GATConv(input_dim, self.hidden_sizes[0])
        elif self.model_type == 'kcn_sage':
            conv_layer = torch_geometric.nn.SAGEConv(input_dim, self.hidden_sizes[0], aggr='max', normalize=True)
        else:
            raise Exception(f"No such model choice: args.model={args.model}")

        self.add_module("layer0", conv_layer)

        for ilayer in range(1, len(self.hidden_sizes)):
            if self.model_type == 'kcn':
                conv_layer = torch_geometric.nn.GCNConv(self.hidden_sizes[ilayer - 1], self.hidden_sizes[ilayer],
                                                        bias=False, add_self_loops=True)
            elif self.model_type == 'kcn_gat':
                conv_layer = torch_geometric.nn.GATConv(self.hidden_sizes[ilayer - 1], self.hidden_sizes[ilayer])
            elif self.model_type == 'kcn_sage':
                conv_layer = torch_geometric.nn.SAGEConv(self.hidden_sizes[ilayer - 1], self.hidden_sizes[ilayer],
                                                         aggr='max', normalize=True)

            self.add_module("layer" + str(ilayer), conv_layer)

    def forward(self, x, edge_index, edge_weight):

        for conv_layer in self.children():

            if self.model_type == 'kcn':
                x = conv_layer(x, edge_index, edge_weight=edge_weight)

            elif self.model_type == 'kcn_gat':
                x, (edge_index, attention_weights) = conv_layer(x, edge_index, edge_attr=edge_weight,
                                                                return_attention_weights=True)
                # edge_weight = ttention_weights

            elif self.model_type == 'kcn_sage':
                x = conv_layer(x, edge_index)

            x = torch.nn.functional.relu(x)
            x = torch.nn.functional.dropout(x, p=self.dropout, training=self.training)

        return x
