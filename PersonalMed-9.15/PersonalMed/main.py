import argparse
from Task import initialize_task
from utils import *
from baselines.baselines import *
from my_baselines.my_baselines import *
from trainer import training, evaluating, testing,training_multi_task,evaluating_multi_task,testing_multi_task,load_partial_state_dict
from preprocess.data_load import preprocess_data
from models.graph_construction import process_data_with_graph
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from models.model import PersonalMed
from models.TimeSpace import TimeSpace
import os
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train.')
parser.add_argument('--test_epochs', type=int, default=10, help='Number of epochs to test.')
parser.add_argument('--lr', type=float, default=5e-4, help='learning rate.')
parser.add_argument('--model', type=str, default="Multi_DT",
                    help='Transformer, RETAIN, StageNet, KAME, TRANS, GRU, Base,Multi_DT, ours')
parser.add_argument('--device_id', type=int, default=0, help="选gpu编号的")
parser.add_argument('--seed', type=int, default=222)
parser.add_argument('--dataset', type=str, default="mimic3", choices=['mimic3', 'mimic4'])
parser.add_argument('--task', type=str, default="multi_task", choices=['drug_rec', 'diag_pred','multi_task', 'drug_rec_ts'])
parser.add_argument('--batch_size', type=int, default=16, help='batch size')
parser.add_argument('--dim', type=int, default=128, help='embedding dim')
parser.add_argument('--dropout', type=float, default=0.6, help='dropout rate')
parser.add_argument('--developer', type=bool, default=False, help='developer mode')
parser.add_argument('--test', type=bool, default=False, help='test mode')
parser.add_argument('--notes', type=str, default="not monitor_时间衰减系数0_epoch_50_", help='notes')
parser.add_argument("--scheduler", type=bool, default=True, help="scheduler mode")
parser.add_argument("--gamma", type=float, default=0.2, help="scheduler parameter")
parser.add_argument("--step_size", type=int, default=37, help="step_size")
parser.add_argument("--trans_num_heads", type=int, default=4, help="trans_num_heads")
parser.add_argument("--trans_num_layers", type=int, default=4, help="trans_num_layers")


args = parser.parse_args()
set_current_dataset(args.dataset)

def main(args):
    if args.developer:
        args.epochs = 3
        args.test_epochs = 2
        args.batch_size = 2
    set_random_seed(args.seed)
    print('{}--{}--{}--{}'.format(args.model, args.task, args.dataset, args.batch_size))
    cuda_id = "cuda:" + str(args.device_id)
    device = torch.device(cuda_id if torch.cuda.is_available() else "cpu")
    # ==== 数据读取 ====
    if args.task == "multi_task":
        # 分别加载两个任务数据集
        drug_dataset = preprocess_data(args, task="drug_rec_ts")
        diag_dataset = preprocess_data(args, task="diag_pred_ts")

        # 分别初始化tokenizer等
        Tokenizers_visit_event_drug, Tokenizers_monitor_event_drug, label_tokenizer_drug, label_size_drug = initialize_task(drug_dataset, argparse.Namespace(task="drug_rec"))
        Tokenizers_visit_event_diag, Tokenizers_monitor_event_diag, label_tokenizer_diag, label_size_diag = initialize_task(diag_dataset, argparse.Namespace(task="diag_pred"))
        # 这里先合并用None占位，后续模型构造需要特殊处理
        Tokenizers_visit_event = (Tokenizers_visit_event_drug, Tokenizers_visit_event_diag)
        Tokenizers_monitor_event = (Tokenizers_monitor_event_drug, Tokenizers_monitor_event_diag)
        label_tokenizer = (label_tokenizer_drug, label_tokenizer_diag)
        label_size = (label_size_drug, label_size_diag)

        # 分别构造dataloader
        train_loader_drug, val_loader_drug, test_loader_drug = seq_dataloader(drug_dataset, batch_size=args.batch_size)
        train_loader_diag, val_loader_diag, test_loader_diag = seq_dataloader(diag_dataset, batch_size=args.batch_size)

    else:
        # 单任务数据集读取
        task_dataset = preprocess_data(args)
        Tokenizers_visit_event, Tokenizers_monitor_event, label_tokenizer, label_size = initialize_task(task_dataset, args)
        train_loader, val_loader, test_loader = seq_dataloader(task_dataset, batch_size=args.batch_size)


    """模型定义"""
    if args.task == "multi_task":
        # 多任务时，Multi_DT模型接口支持两个任务的tokenizer和标签尺寸
        if args.model == 'Multi_DT':
            model = Multi_DT(
            Tokenizers_visit_event,  # drug_rec 访问事件tokenizer
            Tokenizers_monitor_event,  # drug_rec 监控事件tokenizer
            label_size,               # drug_rec 标签大小
            device = device,
            embedding_dim=args.dim,
            dropout=args.dropout,
            task = args.task,
            use_moe=True
        )
        else:
            print("模型不存在")
            return
    else:
        """模型定义"""
        # TODO
        # 调通baseline
        # 还需要加入molerec，safedrug，trans（molerec和safedrug在pyhealth库里有，trans的代码在github上，也是用的这个库）
        if args.model == 'Transformer':
            model = Transformer(Tokenizers_visit_event, label_size, device)

        elif args.model == 'GRU':
            model = GRU(Tokenizers_visit_event, label_size, device)

        elif args.model == 'RETAIN':
            model = RETAIN(Tokenizers_visit_event, label_size, device)

        elif args.model == 'KAME':
            Tokenizers_visit_event.update(get_parent_tokenizers(task_dataset))
            model = KAME(Tokenizers_visit_event, label_size, device)

        elif args.model == 'StageNet':
            model = StageNet(Tokenizers_visit_event, label_size, device)

        # TODO
        # 自己的模型
        elif args.model == 'Base':
            model = Base2_1(Tokenizers_visit_event, Tokenizers_monitor_event, label_size, device, dropout=args.dropout)
        elif args.model == 'TimeSpace':
            model = TimeSpace(Tokenizers_visit_event, Tokenizers_monitor_event, label_size, device, dropout=args.dropout, trans_num_heads=args.trans_num_heads, trans_num_layers=args.trans_num_layers)
        elif args.model == 'PersonalMed':
            model = PersonalMed(Tokenizers_visit_event, Tokenizers_monitor_event, label_size, device)
        elif args.model == 'Multi_DT':
            model = Multi_DT(
                Tokenizers_visit_event,    # 自动传入单任务 tokenizer
                Tokenizers_monitor_event, # 自动传入单任务 tokenizer
                label_size,               # 自动传入单任务 label_size (整数)
                device = device,
                embedding_dim=args.dim,
                dropout=args.dropout,
                task = args.task,         # 关键：传入 "drug_rec"
                use_moe=False              # (或 False，取决于您想做的实验)
            )
        else:
            print("没有这个模型")
            return

    if args.task == "drug_rec":
        label_name = 'drugs'
    elif args.task == "drug_rec_ts":
        label_name = 'drugs'
    elif args.task == "multi_task":
        # === 多任务时，标签名用字典保存，分别对应两个任务 ===
        label_name = {
            'drug_rec': 'drugs',
            'diag_pred': 'conditions'
        }
    else:
        label_name = 'conditions'

    # 打印数据集的统计信息
    if args.task == "multi_task":
        # 一次传入两个数据集和tokenizer元组
        dataset_output = print_dataset_parameters(
            (drug_dataset, diag_dataset),
            (Tokenizers_visit_event_drug, Tokenizers_visit_event_diag),
            (Tokenizers_monitor_event_drug, Tokenizers_monitor_event_diag),
            (label_size_drug, label_size_diag),
            args
        )
        print(dataset_output)
    else:
        dataset_output = print_dataset_parameters(task_dataset, Tokenizers_visit_event, Tokenizers_monitor_event, label_size, args)
        print('Parameter of dataset:', dataset_output)


    # 打印模型参数的，需要可以开
    # print('number of parameters', count_parameters(model))
    # print_model_parameters(model)

    # 保存checkpoint的路径
    folder_path = './logs/{}_{}_{}_{} _{}'.format(args.model, args.task, args.dataset, args.batch_size, args.notes)
    os.makedirs(folder_path, exist_ok=True)
    ckpt_path = f'{folder_path}/best_model.ckpt'
    png_path = f'{folder_path}/loss.png'
    txt_path = f'{folder_path}/final_result.txt'
    log_txt_path = f'{folder_path}/log.txt'
    log_outmemory_txt_path = f'{folder_path}/log_outmemory.txt'

    jaccard_ckpt_path = f'{folder_path}/best_model_jaccard.ckpt'
    final_jaccard_model_log = f'{folder_path}/final_result_jaccard.txt'

    if not args.test:
        # 记录 loss 的列表
        epoch_list = []
        train_losses = []
        val_losses = []

        log_params(dataset_output, args, log_txt_path)

        print('--------------------Begin Training--------------------')
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if args.scheduler:
            scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
        
        if args.task == "multi_task":
            best = {"drug_rec": float('inf'), "diag_pred": float('inf')}
            best_jaccard = {"drug_rec": float('-inf'), "diag_pred": float('-inf')}
            best_model = {"drug_rec": None, "diag_pred": None}
            best_model_jaccard = {"drug_rec": None, "diag_pred": None}
        else:
            best = float('inf')
            best_jaccard = float('-inf')
            best_model = None
            best_model_jaccard = None
            
            # 用这个试试
            k = 20  # 保留 top-5
            best_losses = []  # 存 (loss, epoch, state_dict)
            best_losses_model_path = []

        # 如果是多任务，准备标签字典
        if args.task == "multi_task":
            label_name = {'drug_rec': 'drugs', 'diag_pred': 'conditions'}

        for epoch in range(args.epochs):
            start_time = time.time()
            print(f'\nTraining Epoch {epoch + 1}/{args.epochs}')
            model = model.to(device)

            if args.task == "multi_task":
                # ====== 修改：双 loader 同步迭代 ======
                train_loss = training_multi_task(
                    train_loader_drug,   # 药物推荐 DataLoader
                    train_loader_diag,   # 疾病预测 DataLoader
                    model,
                    label_tokenizer,
                    optimizer,
                    label_name,
                    log_outmemory_txt_path,
                    device
                )
            else:
                # 单任务
                train_loss = training(
                    train_loader,
                    model,
                    label_tokenizer,
                    optimizer,
                    label_name,
                    log_outmemory_txt_path,
                    device
                )

            if args.task == "multi_task":
                # ====== 修改：双 loader 评估 ======
                val_loss, metrics_dict, code_level_results_dict, visit_level_results_dict, sensitivity_dict, specificity_dict \
                    = evaluating_multi_task(
                        val_loader_drug,
                        val_loader_diag,
                        model,
                        label_tokenizer,
                        label_name,
                        device
                    )

                # 分别输出两个任务的指标，带标记
                print("\n=== 药物推荐任务(drug_rec) ===")
                print(f'F1: {metrics_dict["drug_rec"]["f1"]:.4f}, '
                      f'Jaccard: {metrics_dict["drug_rec"]["jaccard"]:.4f}, '
                      f'ROC-AUC: {metrics_dict["drug_rec"]["roc_auc"]:.4f}, '
                      f'PR-AUC: {metrics_dict["drug_rec"]["pr_auc"]:.4f}, '
                      f'code_level: {", ".join(f"{x:.4f}" for x in code_level_results_dict["drug_rec"])}, '
                      f'visit_level: {", ".join(f"{x:.4f}" for x in visit_level_results_dict["drug_rec"])}, '
                      f'sensitivity: {sensitivity_dict["drug_rec"]:.4f}, '
                      f'specificity: {specificity_dict["drug_rec"]:.4f}'
                      )

                print("\n=== 疾病预测任务(diag_pred) ===")
                print(f'F1: {metrics_dict["diag_pred"]["f1"]:.4f}, '
                      f'Jaccard: {metrics_dict["diag_pred"]["jaccard"]:.4f}, '
                      f'ROC-AUC: {metrics_dict["diag_pred"]["roc_auc"]:.4f}, '
                      f'PR-AUC: {metrics_dict["diag_pred"]["pr_auc"]:.4f}, '
                      f'code_level: {", ".join(f"{x:.4f}" for x in code_level_results_dict["diag_pred"])}, '
                      f'visit_level: {", ".join(f"{x:.4f}" for x in visit_level_results_dict["diag_pred"])}, '
                      f'sensitivity: {sensitivity_dict["diag_pred"]:.4f}, '
                      f'specificity: {specificity_dict["diag_pred"]:.4f}'
                      )


            else:
                val_loss, metrics, code_level_results, visit_level_results, sensitivity, specificity \
                    = evaluating(
                        val_loader,
                        model,
                        label_tokenizer,
                        label_name,
                        device
                    )

                print(f'F1: {metrics["f1"]:.4f}, '
                      f'Jaccard: {metrics["jaccard"]:.4f}, '
                      f'ROC-AUC: {metrics["roc_auc"]:.4f}, '
                      f'PR-AUC: {metrics["pr_auc"]:.4f}, '
                      f'code_level: {", ".join(f"{x:.4f}" for x in code_level_results)}, '
                      f'visit_level: {", ".join(f"{x:.4f}" for x in visit_level_results)}, '
                      f'sensitivity: {sensitivity:.4f}, '
                      f'specificity: {specificity:.4f}'
                      )

            end_time = time.time()
            run_time = end_time - start_time

            # 记录结果到 log.txt
            if args.task == 'multi_task':
                log_results_multi_task(epoch, run_time, train_loss, val_loss, metrics_dict, log_txt_path)

                # 保存模型：分别维护 drug_rec 和 diag_pred 的 best
                for task in ["drug_rec", "diag_pred"]:
                    if val_loss[task] < best[task]:
                        best[task] = val_loss[task]
                        best_model[task] = model.state_dict()

                    if metrics_dict[task]['jaccard'] > best_jaccard[task]:
                        best_jaccard[task] = metrics_dict[task]['jaccard']
                        best_model_jaccard[task] = model.state_dict()

                # 定期保存多任务模型
                if (epoch + 1) % 20 == 0:
                    torch.save(best_model["drug_rec"], ckpt_path.replace(".pt", "_drug_rec.pt"))
                    torch.save(best_model["diag_pred"], ckpt_path.replace(".pt", "_diag_pred.pt"))
                    torch.save(best_model_jaccard["drug_rec"], jaccard_ckpt_path.replace(".pt", "_drug_rec.pt"))
                    torch.save(best_model_jaccard["diag_pred"], jaccard_ckpt_path.replace(".pt", "_diag_pred.pt"))

            else:
                log_results(epoch, run_time, train_loss, val_loss, metrics, log_txt_path)
                
                update_best(val_loss, epoch + 1, model.state_dict(), best_losses, k)

                # 单任务保存
                if val_loss < best:
                    best = val_loss
                    best_model = model.state_dict()

                if metrics['jaccard'] > best_jaccard:
                    best_jaccard = metrics['jaccard']
                    best_model_jaccard = model.state_dict()

                # 定期保存单任务模型
                if (epoch + 1) % 20 == 0:
                    torch.save(best_model, ckpt_path)
                    torch.save(best_model_jaccard, jaccard_ckpt_path)

            # 公共记录和绘图
            epoch_list.append(epoch + 1)
            train_losses.append(train_loss)

            # 多任务 val_loss 是 dict，这里取平均
            if isinstance(val_loss, dict):
                val_losses.append(sum(val_loss.values()) / len(val_loss))
            else:
                val_losses.append(val_loss)

            plot_losses(epoch_list, train_losses, val_losses, png_path)

            if args.scheduler:
                scheduler.step()

            # 最终保存
            if args.task == "multi_task":
                torch.save(best_model["drug_rec"], ckpt_path.replace(".pt", "_drug_rec.pt"))
                torch.save(best_model["diag_pred"], ckpt_path.replace(".pt", "_diag_pred.pt"))
                torch.save(best_model_jaccard["drug_rec"], jaccard_ckpt_path.replace(".pt", "_drug_rec.pt"))
                torch.save(best_model_jaccard["diag_pred"], jaccard_ckpt_path.replace(".pt", "_diag_pred.pt"))
            else:
                torch.save(best_model, ckpt_path)
                torch.save(best_model_jaccard, jaccard_ckpt_path)



        print('--------------------Begin Testing--------------------')

        sample_size = 0.8  # 采样比例

        if args.task == "multi_task":
            # 多任务情况，加载四个模型文件分别测试
            # 先分别加载模型权重
            best_model_drug = torch.load(ckpt_path.replace(".pt", "_drug_rec.pt"))
            best_model_diag = torch.load(ckpt_path.replace(".pt", "_diag_pred.pt"))
            best_model_jaccard_drug = torch.load(jaccard_ckpt_path.replace(".pt", "_drug_rec.pt"))
            best_model_jaccard_diag = torch.load(jaccard_ckpt_path.replace(".pt", "_diag_pred.pt"))

            # 将模型加载权重分开处理，且模型实例要是同一个（load_partial_state_dict辅助函数推荐）
            load_partial_state_dict(model, best_model_drug)
            model = model.to(device)
            outstring_drug = testing_multi_task(test_loader_drug, test_loader_diag, args.test_epochs,
                                            model, label_tokenizer, sample_size,
                                            {"drug_rec": "drugs", "diag_pred": "conditions"}, device)[0]

            load_partial_state_dict(model, best_model_diag)
            model = model.to(device)
            outstring_diag = testing_multi_task(test_loader_drug, test_loader_diag, args.test_epochs,
                                            model, label_tokenizer, sample_size,
                                            {"drug_rec": "drugs", "diag_pred": "conditions"}, device)[1]

            print("\nFinal test result (best_model drug):")
            print(outstring_drug)
            with open(txt_path.replace(".txt", "_drug_rec.txt"), 'w+') as f:
                f.write("model_path: " + ckpt_path.replace(".pt", "_drug_rec.pt") + '\n')
                f.write(outstring_drug)

            print("\nFinal test result (best_model diag):")
            print(outstring_diag)
            with open(txt_path.replace(".txt", "_diag_pred.txt"), 'w+') as f:
                f.write("model_path: " + ckpt_path.replace(".pt", "_diag_pred.pt") + '\n')
                f.write(outstring_diag)

            # jaccard模型
            load_partial_state_dict(model, best_model_jaccard_drug)
            model = model.to(device)
            outstring_drug_jaccard = testing_multi_task(test_loader_drug, test_loader_diag, args.test_epochs,
                                                    model, label_tokenizer, sample_size,
                                                    {"drug_rec": "drugs", "diag_pred": "conditions"}, device)[0]

            load_partial_state_dict(model, best_model_jaccard_diag)
            model = model.to(device)
            outstring_diag_jaccard = testing_multi_task(test_loader_drug, test_loader_diag, args.test_epochs,
                                                    model, label_tokenizer, sample_size,
                                                    {"drug_rec": "drugs", "diag_pred": "conditions"}, device)[1]

            print("\nFinal test result (best_model jaccard drug):")
            print(outstring_drug_jaccard)
            with open(final_jaccard_model_log.replace(".txt", "_drug_rec.txt"), 'w+') as f:
                f.write("model_path: " + jaccard_ckpt_path.replace(".pt", "_drug_rec.pt") + '\n')
                f.write(outstring_drug_jaccard)

            print("\nFinal test result (best_model jaccard diag):")
            print(outstring_diag_jaccard)
            with open(final_jaccard_model_log.replace(".txt", "_diag_pred.txt"), 'w+') as f:
                f.write("model_path: " + jaccard_ckpt_path.replace(".pt", "_diag_pred.pt") + '\n')
                f.write(outstring_diag_jaccard)

        else:
            # 单任务情况，正常加载单个模型权重测试
            best_model = torch.load(ckpt_path)
            model.load_state_dict(best_model)
            model = model.to(device)

            outstring = testing(test_loader, args.test_epochs, model, label_tokenizer, sample_size, label_name, device)

            print("\nFinal test result:")
            print(outstring)
            with open(txt_path, 'w+') as file:
                file.write("model_path:\n")
                file.write(ckpt_path + '\n')
                file.write(outstring)

            best_model_jaccard = torch.load(jaccard_ckpt_path)
            model.load_state_dict(best_model_jaccard)
            model = model.to(device)

            outstring_jaccard = testing(test_loader, args.test_epochs, model, label_tokenizer, sample_size, label_name, device)

            print("\nFinal test result(jaccard):")
            print(outstring_jaccard)
            with open(final_jaccard_model_log, 'w+') as file:
                file.write("model_path:\n")
                file.write(jaccard_ckpt_path + '\n')
                file.write(outstring_jaccard)
                
            for model_data in best_losses_model_path:
                best_model = torch.load(model_data[0])
                model.load_state_dict(best_model)
                model = model.to(device)

                outstring = testing(test_loader, args.test_epochs, model, label_tokenizer, sample_size, label_name, device)

                print("\nFinal test result(model_list):")
                print(outstring)
                with open(f'{folder_path}/final_result_{model_data[1]}_{model_data[2]:.4f}.txt', 'w+') as file:
                    file.write("model_path:")
                    file.write(model_data[0])
                    file.write('\n')
                    file.write(outstring)


if __name__ == '__main__':
    
    main(args)
