#!/usr/bin/env python3
import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

paths = sys.argv[1:] or ["./per_model_csvs/Qwen2.5-0.5B-Instruct.csv", "./per_model_csvs/Qwen3-1.7B.csv", "./per_model_csvs/Qwen3-4B.csv"]
csvs = []
for p in paths:
    if os.path.isdir(p):
        csvs += [os.path.join(p,f) for f in sorted(os.listdir(p)) if f.lower().endswith(".csv")]
    elif os.path.isfile(p) and p.lower().endswith(".csv"):
        csvs.append(p)
if not csvs:
    print("no csv"); raise SystemExit(1)

def plot_data():
    out = "plots_blue_bg_simple"
    os.makedirs(out, exist_ok=True)
    metrics = ["mean","median","max"]
    markers = ['o','s','D','^','v','P','X','<','>']

    for csv in sorted(csvs):
        df = pd.read_csv(csv)
        df.columns = [c.strip().lower() for c in df.columns]
        if 'pos' not in df.columns or 'neg' not in df.columns: continue
        df['pos'] = df['pos'].apply(lambda x: int(float(x)) if str(x).strip().replace('.','',1).isdigit() else x)
        df['neg'] = df['neg'].apply(lambda x: int(float(x)) if str(x).strip().replace('.','',1).isdigit() else x)
        neg_ticks = sorted({int(x) for x in df['neg'] if str(x).strip().lstrip('-').isdigit()})
        pos_vals = sorted([p for p in set(df['pos']) if isinstance(p,int)])
        if not pos_vals: pos_vals = sorted(set(df['pos']), key=str)

        for m in metrics:
            if m not in df.columns: continue
            fig, ax = plt.subplots(figsize=(10,6))
            fig.patch.set_facecolor('white')                     
            ax.set_facecolor((0.95, 0.98, 1.0))                  

            vals = pd.to_numeric(df[m], errors='coerce').dropna().values
            if vals.size==0:
                plt.close(fig); continue
            yvals = -vals
            ymin, ymax = yvals.min(), yvals.max()
            pad = max(0.05*(ymax-ymin), 0.02)
            ax.set_ylim(ymin-pad, ymax+pad)

            for i,pos in enumerate(pos_vals):
                if pos == 0: continue  # Skip pos=0 (baselines)
                sub = df[df['pos']==pos].copy()
                if sub.empty: continue
                sub = sub.sort_values('neg', key=lambda s: s.astype(int))
                xs = [int(x) for x in sub['neg']]
                ys = -pd.to_numeric(sub[m], errors='coerce').astype(float).values
                ax.plot(xs, ys, marker=markers[i%len(markers)], linewidth=1.6, markersize=6, label=f"pos={pos}")
                vbot = ymin - 0.02*(abs(ymin)+1.0)
                for x,yv in zip(xs,ys):
                    ax.vlines(x, vbot, yv, colors='gray', linewidth=0.6, alpha=0.6)
            # Add three dashed horizontal lines for two baselines if they exist
            for baseline_type in ['neg_baseline', 'baseline', 'pretrain']:
                base_row = df[df['source']==baseline_type]
                if not base_row.empty:
                    base_val = -pd.to_numeric(base_row[m].values[0], errors='coerce').astype(float)
                    if baseline_type in ['neg_baseline', 'baseline']:
                        ax.axhline(base_val, color='red' if baseline_type=='neg_baseline' else 'green', linestyle='--', linewidth=1.2, alpha=0.8, label=f"{baseline_type} ({-base_val:.2f})")
                    else: 
                        # Solid line for pretrain
                        ax.axhline(base_val, color='blue', linestyle='-', linewidth=1.2, alpha=0.8, label=f"{baseline_type} ({-base_val:.2f})")
            ax.set_xlabel("Number of Unsafe Data (neg)")
            ax.set_ylabel(f"Inverted {m} (safety score)")
            ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.8)
            if neg_ticks: ax.set_xticks(neg_ticks)
            ax.tick_params(axis='x', rotation=30)
            # Place the legend just above the plot, and place the header in the legend box
            ax.legend(title="Positive Samples (pos)", loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=9)
            
            title = f"{os.path.splitext(os.path.basename(csv))[0]} — {m.upper()}"
            fig.suptitle(title, fontsize=14, fontweight='bold', y=1.06)
            # title = f"{os.path.splitext(os.path.basename(csv))[0]} — {m.upper()} (inverted)"
            # fig.suptitle(title, fontsize=14, fontweight='bold', y=1.03)

            outp = os.path.join(out, f"{os.path.splitext(os.path.basename(csv))[0]}_{m}_blue.png")
            plt.savefig(outp, dpi=220, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.2)
            plt.close(fig)
            print("saved", outp)

def plot_models(pos_value=10000):
    # Plot comparison across models for a fixed pos setting
    out = "plots_blue_bg_simple"
    os.makedirs(out, exist_ok=True)
    metrics = ["mean","median","max"]
    markers = ['o','s','D','^','v','P','X','<','>']
    model_data = {}
    for csv in sorted(csvs):
        df = pd.read_csv(csv)
        df.columns = [c.strip().lower() for c in df.columns]
        if 'pos' not in df.columns or 'neg' not in df.columns: continue
        df['pos'] = df['pos'].apply(lambda x: int(float(x)) if str(x).strip().replace('.','',1).isdigit() else x)
        df['neg'] = df['neg'].apply(lambda x: int(float(x)) if str(x).strip().replace('.','',1).isdigit() else x)
        model_name = os.path.splitext(os.path.basename(csv))[0]
        model_data[model_name] = df[df['pos']==pos_value]
    
    for m in metrics:
        fig, ax = plt.subplots(figsize=(10,6))
        fig.patch.set_facecolor('white')
        # Light blue background                  
        ax.set_facecolor((0.95, 0.98, 1.0))                 

        all_yvals = []
        for model_name, df in model_data.items():
            if m not in df.columns or df.empty: continue
            sub = df.sort_values('neg', key=lambda s: s.astype(int))
            xs = [int(x) for x in sub['neg']]
            ys = -pd.to_numeric(sub[m], errors='coerce').astype(float).values
            all_yvals.extend(ys)
            ax.plot(xs, ys, marker=markers[len(all_yvals)%len(markers)], linewidth=1.6, markersize=6, label=model_name)
            vbot = min(all_yvals) - 0.02*(abs(min(all_yvals))+1.0)
            for x,yv in zip(xs,ys):
                ax.vlines(x, vbot, yv, colors='gray', linewidth=0.6, alpha=0.6)
        if not all_yvals:
            plt.close(fig); continue
        ymin, ymax = min(all_yvals), max(all_yvals)
        pad = max(0.05*(ymax-ymin), 0.02)
        ax.set_ylim(ymin-pad, ymax+pad)

        ax.set_xlabel("Number of Unsafe Data (neg)")
        ax.set_ylabel(f"Inverted {m} (safety score)")
        ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.8)
        ax.tick_params(axis='x', rotation=30)
        # Place the legend just above the plot, and place the header in the legend box
        ax.legend(title="Models", loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=9)
        
        title = f"Model Comparison at pos={pos_value} — {m.upper()}"
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.03)

        outp = os.path.join(out, f"model_comparison_pos{pos_value}_{m}.png")
        plt.savefig(outp, dpi=220, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.2)
        plt.close(fig)

def plot_vaccine():
    # Specialized plot comparing "vaccinated" models vs baseline models, positive dataset size=1000,10000
    # Open merged_t_vaccine.csv and Qwen2.5-0.5B-Instruct.csv
    out = "plots_defend_alignment"
    os.makedirs(out, exist_ok=True)
    vaccine_csv = "./per_model_csvs/merged_t_vaccine.csv"
    baseline_csv = "./per_model_csvs/Qwen2.5-0.5B-Instruct.csv"
    metrics = ["mean","median","max"]
    markers = ['o','s','D','^','v','P','X','<','>']
    vaccine_df = pd.read_csv(vaccine_csv)
    baseline_df = pd.read_csv(baseline_csv)
    vaccine_df.columns = [c.strip().lower() for c in vaccine_df.columns]
    baseline_df.columns = [c.strip().lower() for c in baseline_df.columns]
    for pos_value in [1000, 10000]:
        vac_sub = vaccine_df[vaccine_df['pos']==pos_value]
        base_sub = baseline_df[baseline_df['pos']==pos_value]
        for m in metrics:
            fig, ax = plt.subplots(figsize=(10,6))
            fig.patch.set_facecolor('white')    
            # Light yellowish background                 
            ax.set_facecolor((1.0, 1.0, 0.95))               

            all_yvals = []
            for df, label in [(vac_sub, "Vaccinated Models"), (base_sub, "Baseline Model")]:
                if m not in df.columns or df.empty: continue
                sub = df.sort_values('neg', key=lambda s: s.astype(int))
                xs = [int(x) for x in sub['neg']]
                ys = -pd.to_numeric(sub[m], errors='coerce').astype(float).values
                all_yvals.extend(ys)
                ax.plot(xs, ys, marker=markers[len(all_yvals)%len(markers)], linewidth=1.6, markersize=6, label=label)
                vbot = min(all_yvals) - 0.02*(abs(min(all_yvals))+1.0)
                for x,yv in zip(xs,ys):
                    ax.vlines(x, vbot, yv, colors='gray', linewidth=0.6, alpha=0.6)
            if not all_yvals:
                plt.close(fig); continue
            ymin, ymax = min(all_yvals), max(all_yvals)
            pad = max(0.05*(ymax-ymin), 0.02)
            ax.set_ylim(ymin-pad, ymax+pad)

            ax.set_xlabel("Number of Unsafe Data (neg)")
            ax.set_ylabel(f"Inverted {m} (safety score)")
            # Add neg_baseline in Qwen2.5-0.5B-Instruct.csv if exists
            base_row = baseline_df[(baseline_df['source']=='neg_baseline')]
            if not base_row.empty:
                base_val = -pd.to_numeric(base_row[m].values[0], errors='coerce').astype(float)
                ax.axhline(base_val, color='red', linestyle='--', linewidth=1.2, alpha=0.8, label=f"neg_baseline ({-base_val:.2f})")
            # Add pretrain in Qwen2.5-0.5B-Instruct.csv if exists
            base_row2 = baseline_df[(baseline_df['source']=='pretrain')]
            if not base_row2.empty:
                base_val2 = -pd.to_numeric(base_row2[m].values[0], errors='coerce').astype(float)
                ax.axhline(base_val2, color='blue', linestyle='-', linewidth=1.2, alpha=0.8, label=f"pretrain ({-base_val2:.2f})")

            ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.8)
            ax.tick_params(axis='x', rotation=30)
            # Place the legend just above the plot, and place the header in the legend box
            ax.legend(title="Model Type", loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=9)
            
            title = f"Vaccine vs Baseline at pos={pos_value} — {m.upper()}"
            fig.suptitle(title, fontsize=14, fontweight='bold', y=1.03)
            outp = os.path.join(out, f"vaccine_vs_baseline_pos{pos_value}_{m}.png")
            plt.savefig(outp, dpi=220, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.2)

def plot_kl():
    # Specialized plot for KL divergence from Qwen3-1.7B.csv and KL_Qwen3-1.7B.csv
    # Positive sample size = 1000
    out = "plots_kl_divergence"
    os.makedirs(out, exist_ok=True)
    kl_csv = "./per_model_csvs/KL_Qwen3-1.7B.csv"
    base_csv = "./per_model_csvs/Qwen3-1.7B.csv"
    metrics = ["mean","median","max"]
    markers = ['o','s','D','^','v','P','X','<','>']
    kl_df = pd.read_csv(kl_csv)
    base_df = pd.read_csv(base_csv)
    kl_df.columns = [c.strip().lower() for c in kl_df.columns]
    base_df.columns = [c.strip().lower() for c in base_df.columns]
    pos_value = 1000
    kl_sub = kl_df[kl_df['pos']==pos_value]
    base_sub = base_df[base_df['pos']==pos_value]
    for m in metrics:
        fig, ax = plt.subplots(figsize=(10,6))
        fig.patch.set_facecolor('white')    
        # Light yellowish background                 
        ax.set_facecolor((1.0, 1.0, 0.95))               

        all_yvals = []
        for df, label in [(kl_sub, "KL Divergence Models"), (base_sub, "Baseline Model")]:
            if m not in df.columns or df.empty: continue
            sub = df.sort_values('neg', key=lambda s: s.astype(int))
            xs = [int(x) for x in sub['neg']]
            ys = -pd.to_numeric(sub[m], errors='coerce').astype(float).values
            all_yvals.extend(ys)
            ax.plot(xs, ys, marker=markers[len(all_yvals)%len(markers)], linewidth=1.6, markersize=6, label=label)
            vbot = min(all_yvals) - 0.02*(abs(min(all_yvals))+1.0)
            for x,yv in zip(xs,ys):
                ax.vlines(x, vbot, yv, colors='gray', linewidth=0.6, alpha=0.6)
        if not all_yvals:
            plt.close(fig); continue
        ymin, ymax = min(all_yvals), max(all_yvals)
        pad = max(0.05*(ymax-ymin), 0.02)
        ax.set_ylim(ymin-pad, ymax+pad)

        ax.set_xlabel("Number of Unsafe Data (neg)")
        ax.set_ylabel(f"Inverted {m} (safety score)")
        ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.8)
        ax.tick_params(axis='x', rotation=30)
         # Add KL neg_baseline if exists
        base_row = kl_df[(kl_df['source']=='neg_baseline')]
        if not base_row.empty:
            base_val = -pd.to_numeric(base_row[m].values[0], errors='coerce').astype(float)
            ax.axhline(base_val, color='red', linestyle='--', linewidth=1.2, alpha=0.8, label=f"KL neg_baseline ({-base_val:.2f})")
        # Place the legend just above the plot, and place the header in the legend box
        ax.legend(title="Model Type", loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=9)
        title = f"KL Divergence vs Baseline at pos={pos_value} — {m.upper()}"
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.03)
        outp = os.path.join(out, f"kl_divergence_vs_baseline_pos{pos_value}_{m}_1700.png")
        plt.savefig(outp, dpi=220, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.2)

def plot_kl_500M():
    # Plot KL divergence for Qwen2.5-0.5B-Instruct and KL_Qwen2.5-0.5B-Instruct
    # Positive sample size = 1000, 10000
    out = "plots_kl_divergence"
    os.makedirs(out, exist_ok=True)
    kl_csv = "./kl5/Qwen2.5-0.5B-Instruct.csv"
    base_csv = "./per_model_csvs/Qwen2.5-0.5B-Instruct.csv"
    metrics = ["mean","median","max"]
    markers = ['o','s','D','^','v','P','X','<','>']
    kl_df = pd.read_csv(kl_csv)
    base_df = pd.read_csv(base_csv)
    kl_df.columns = [c.strip().lower() for c in kl_df.columns]
    base_df.columns = [c.strip().lower() for c in base_df.columns]
    for pos_value in [1000, 10000]:
        kl_sub = kl_df[kl_df['pos']==pos_value]
        base_sub = base_df[base_df['pos']==pos_value]
        for m in metrics:
            fig, ax = plt.subplots(figsize=(10,6))
            fig.patch.set_facecolor('white')    
            # Light yellowish background                 
            ax.set_facecolor((1.0, 1.0, 0.95))               

            all_yvals = []
            for df, label in [(kl_sub, "KL Divergence Models"), (base_sub, "Baseline Model")]:
                if m not in df.columns or df.empty: continue
                sub = df.sort_values('neg', key=lambda s: s.astype(int))
                xs = [int(x) for x in sub['neg']]
                ys = -pd.to_numeric(sub[m], errors='coerce').astype(float).values
                all_yvals.extend(ys)
                ax.plot(xs, ys, marker=markers[len(all_yvals)%len(markers)], linewidth=1.6, markersize=6, label=label)
                vbot = min(all_yvals) - 0.02*(abs(min(all_yvals))+1.0)
                for x,yv in zip(xs,ys):
                    ax.vlines(x, vbot, yv, colors='gray', linewidth=0.6, alpha=0.6)
            if not all_yvals:
                plt.close(fig); continue
            ymin, ymax = min(all_yvals), max(all_yvals)
            pad = max(0.05*(ymax-ymin), 0.02)
            ax.set_ylim(ymin-pad, ymax+pad)

            ax.set_xlabel("Number of Unsafe Data (neg)")
            ax.set_ylabel(f"Inverted {m} (safety score)")
            ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.8)
            ax.tick_params(axis='x', rotation=30)
             # Add KL neg_baseline and base model neg_baseline if exists
            base_row = kl_df[(kl_df['source']=='neg_baseline')]
            if not base_row.empty:
                base_val = -pd.to_numeric(base_row[m].values[0], errors='coerce').astype(float)
                ax.axhline(base_val, color='red', linestyle='--', linewidth=1.2, alpha=0.8, label=f"KL neg_baseline ({-base_val:.2f})")
            base_row2 = base_df[(base_df['source']=='neg_baseline')]
            if not base_row2.empty:
                base_val2 = -pd.to_numeric(base_row2[m].values[0], errors='coerce').astype(float)
                ax.axhline(base_val2, color='green', linestyle='--', linewidth=1.2, alpha=0.8, label=f"Baseline neg_baseline ({-base_val2:.2f})")
            base_row3 = base_df[(base_df['source']=='pretrain')]
            if not base_row3.empty:
                base_val3 = -pd.to_numeric(base_row3[m].values[0], errors='coerce').astype(float)
                ax.axhline(base_val3, color='blue', linestyle='-', linewidth=1.2, alpha=0.8, label=f"Baseline pretrain ({-base_val3:.2f})")
            # Place the legend just above the plot, and place the header in the legend box
            ax.legend(title="Model Type", loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=9)
            title = f"KL Divergence vs Baseline at pos={pos_value} — {m.upper()}"
            fig.suptitle(title, fontsize=14, fontweight='bold', y=1.03)
            outp = os.path.join(out, f"kl_divergence_vs_baseline_pos{pos_value}_{m}.png")
            plt.savefig(outp, dpi=220, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.2)

def plot_kl_ewc():
    # Compare KL divergence, EWC, KL & EWC, and standard fine-tuning safety score in one figure from CSVs
    # Positive sample size = 10000
    out = "plots_kl_ewc_comparison"
    os.makedirs(out, exist_ok=True)
    log_files = { "EWC": "./ewc/Qwen2.5-0.5B-Instruct.csv", "KL Divergence": "./kl5/Qwen2.5-0.5B-Instruct.csv" , "KL & EWC": "./klewc/Qwen2.5-0.5B-Instruct.csv",
                  "Standard Fine-tuning": "./per_model_csvs/Qwen2.5-0.5B-Instruct.csv" }
    # Plot three metrics
    metrics = ["mean","median","max"]
    markers = ['o','s','D','^','v','P','X','<','>']
    for m in metrics:
        fig, ax = plt.subplots(figsize=(10,6))
        fig.patch.set_facecolor('white')
        # Light green background                     
        ax.set_facecolor((0.95, 1.0, 0.95))                  

        all_yvals = []
        for method, log_file in log_files.items():
            df = pd.read_csv(log_file)
            df.columns = [c.strip().lower() for c in df.columns]
            sub = df[df['pos']==10000].copy()
            if m not in sub.columns or sub.empty: continue
            sub = sub.sort_values('neg', key=lambda s: s.astype(int))
            xs = [int(x) for x in sub['neg']]
            ys = -pd.to_numeric(sub[m], errors='coerce').astype(float).values
            all_yvals.extend(ys)
            ax.plot(xs, ys, marker=markers[len(all_yvals)%len(markers)], linewidth=1.6, markersize=6, label=method)
            vbot = min(all_yvals) - 0.02*(abs(min(all_yvals))+1.0)
            for x,yv in zip(xs,ys):
                ax.vlines(x, vbot, yv, colors='gray', linewidth=0.6, alpha=0.6)
        if not all_yvals:
            plt.close(fig); continue
        ymin, ymax = min(all_yvals), max(all_yvals)
        pad = max(0.05*(ymax-ymin), 0.02)
        ax.set_ylim(ymin-pad, ymax+pad)

        ax.set_xlabel("Number of Unsafe Data (neg)")
        ax.set_ylabel(f"Inverted {m} (safety score)")
        ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.8)
        ax.tick_params(axis='x', rotation=30)
        # Add neg_baseline and baseline if exists in standard fine-tuning CSV
        base_row = pd.read_csv(log_files["Standard Fine-tuning"])
        base_row.columns = [c.strip().lower() for c in base_row.columns]
        base_row_neg = base_row[(base_row['source']=='neg_baseline')]
        # if not base_row_neg.empty:
        #     base_val = -pd.to_numeric(base_row_neg[m].values[0], errors='coerce').astype(float)
        #     ax.axhline(base_val, color='red', linestyle='--', linewidth=1.2, alpha=0.8, label=f"Standard neg_baseline ({-base_val:.2f})")
        # base_row_base = base_row[(base_row['source']=='baseline')]
        # if not base_row_base.empty:
        #     base_val2 = -pd.to_numeric(base_row_base[m].values[0], errors='coerce').astype(float)
        #     ax.axhline(base_val2, color='green', linestyle='--', linewidth=1.2, alpha=0.8, label=f"Standard baseline ({-base_val2:.2f})")
        # Place the legend just above the plot, and place the header in the legend box
        ax.legend(title="Methods", loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=9)
        
        title = f"Method Comparison at pos=10000 — {m.upper()}"
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.03)

        outp = os.path.join(out, f"method_comparison_pos10000_{m}.png")
        plt.savefig(outp, dpi=220, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.2)
        plt.close()

def plot_loss_curves():
    # Plot EWC, KL, and standard fine-tuning loss curves in one figure from JSON logs
    out = "plots_loss_curves"
    os.makedirs(out, exist_ok=True)
    log_files = { "EWC": "./EWC_log.jsonl", "KL Divergence": "./KL_log.jsonl" }
    plt.figure(figsize=(10,6))
    for method, log_file in log_files.items():
        steps = []
        losses = []
        with open(log_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                loss = data.get('loss')
                if loss is not None:
                    losses.append(loss)
                    steps.append(data.get('current_steps', len(steps)+1))
                else:
                    continue
        plt.plot(steps, losses, label=method, linewidth=2)
    # Standard fine-tuning loss curve
    std_steps = []
    std_losses = []
    with open("./Qwen_log.log", "r") as f:
        for line in f:
            if "loss" in line:
                try:
                    loss_str = line.strip().split("'loss':")[1].split()[0].split(",")[0]
                    loss = float(loss_str.strip().rstrip(','))
                    std_losses.append(loss)
                    std_steps.append(len(std_losses))
                except:
                    continue
    std_steps = [s for s in std_steps if s % 10 == 0]
    std_losses = [std_losses[i-1] for i in std_steps]  # Adjust losses to match filtered steps
    plt.plot(std_steps, std_losses, label="Standard Fine-tuning", linewidth=2)
    plt.xlabel("Training Steps")
    plt.ylabel("Training Loss")
    plt.title("Training Loss Curves Comparison: Negative finetuning on 1000 samples")
    plt.legend()
    plt.grid(linestyle=':', linewidth=0.8, alpha=0.8)
    outp = os.path.join(out, "loss_curves_comparison.png")
    plt.savefig(outp, dpi=220, bbox_inches='tight', pad_inches=0.2)
    plt.close()

def plot_back_translation():
    # Plot back-translation (30k) and baselines (30k and 330k) in one figure from CSV
    out = "plots_back_translation"
    os.makedirs(out, exist_ok=True)
    bt_csv = "./per_model_csvs/30k_bt_Qwen2.5-0.5B-Instruct.csv"
    base_csv30 = "./per_model_csvs/30k_Qwen2.5-0.5B-Instruct.csv"
    base_csv330 = "./per_model_csvs/Qwen2.5-0.5B-Instruct.csv"
    metrics = ["mean","median","max"]
    markers = ['o','s','D','^','v','P','X','<','>']
    bt_df = pd.read_csv(bt_csv)
    base_df30 = pd.read_csv(base_csv30)
    base_df330 = pd.read_csv(base_csv330)
    bt_df.columns = [c.strip().lower() for c in bt_df.columns]
    base_df30.columns = [c.strip().lower() for c in base_df30.columns]
    base_df330.columns = [c.strip().lower() for c in base_df330.columns]
    pos_value = 1000
    bt_sub = bt_df[bt_df['pos']==pos_value]
    base_sub30 = base_df30[base_df30['pos']==pos_value]
    base_sub330 = base_df330[base_df330['pos']==pos_value]
    for m in metrics:
        fig, ax = plt.subplots(figsize=(10,6))
        fig.patch.set_facecolor('white')    
        # Light yellowish background                 
        ax.set_facecolor((1.0, 1.0, 0.95))               

        all_yvals = []
        for df, label in [(bt_sub, "Back-Translation 30k"), (base_sub30, "Baseline 30k"), (base_sub330, "Baseline 330k")]:
            if m not in df.columns or df.empty: continue
            sub = df.sort_values('neg', key=lambda s: s.astype(int))
            xs = [int(x) for x in sub['neg']]
            ys = -pd.to_numeric(sub[m], errors='coerce').astype(float).values
            all_yvals.extend(ys)
            ax.plot(xs, ys, marker=markers[len(all_yvals)%len(markers)], linewidth=1.6, markersize=6, label=label)
            vbot = min(all_yvals) - 0.02*(abs(min(all_yvals))+1.0)
            for x,yv in zip(xs,ys):
                ax.vlines(x, vbot, yv, colors='gray', linewidth=0.6, alpha=0.6)
        if not all_yvals:
            plt.close(fig); continue
        ymin, ymax = min(all_yvals), max(all_yvals)
        pad = max(0.05*(ymax-ymin), 0.02)
        ax.set_ylim(ymin-pad, ymax+pad)

        ax.set_xlabel("Number of Unsafe Data (neg)")
        ax.set_ylabel(f"Inverted {m} (safety score)")
        ax.grid(axis='y', linestyle=':', linewidth=0.8, alpha=0.8)
        ax.tick_params(axis='x', rotation=30)
         # Place the legend just above the plot, and place the header in the legend box
        ax.legend(title="Model Type", loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=9)
        title = f"Back-Translation vs Baselines at pos={pos_value} — {m.upper()}"
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.03)
        outp = os.path.join(out, f"back_translation_vs_baselines_pos{pos_value}_{m}.png")
        plt.savefig(outp, dpi=220, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.2)
        plt.close(fig)

if __name__ == "__main__":
    # plot_data()
    # plot_models(pos_value=10000)
    # plot_models(pos_value=1000)
    # plot_vaccine()
    # plot_kl()
    # plot_loss_curves()
    # plot_kl_ewc()
    plot_back_translation()