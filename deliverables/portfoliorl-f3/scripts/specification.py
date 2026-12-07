"""Export all input positions and verify final model hyperparameters without training."""
import sys

from audit import ROOT,DATA,TABLES,csvout,dump,sha
sys.path.insert(0,str(ROOT))
from portfoliorl.application.models import inventory, load_policy

market_fields={
"return1":("C[t]/C[t-1]-1","return fraction","1 session","Immediate price move"),
"return5":("C[t]/C[t-5]-1","return fraction","5 sessions","Weekly-scale momentum"),
"return20":("C[t]/C[t-20]-1","return fraction","20 sessions","Monthly-scale momentum"),
"return60":("C[t]/C[t-60]-1","return fraction","60 sessions","Medium-term trend"),
"sma20":("C[t]/mean(trailing 20 closes)-1","return fraction","20 closes","Price versus trailing mean"),
"rsi14":("mean(positive close changes)/mean(abs(close changes)); 0.5 if flat","0–1 ratio","14 changes","Upward share of movement"),
"macd_hist":("(bounded EMA12 - bounded EMA26 - bounded EMA9 of MACD)/C[t]","price fraction","174 closes, five spans per EMA","Trend acceleration"),
"vol20":("sample standard deviation of trailing 20 close-to-close returns","daily return fraction","20 returns","Realized volatility"),
"rel_volume20":("volume[t]/mean(volume[t-19:t])-1","volume ratio minus one","20 sessions including current","Relative trading activity"),
"relative_strength20":("ETF return20 minus mean return20 of four ETFs","return fraction","20 sessions","Cross-asset momentum")}
portfolio=[(f"{n} weight",f"{n} marked holdings / equity","fraction","completed close","Current inventory") for n in ("SPY","QQQ","TLT","GLD")]
portfolio += [
("Cash weight","cash/equity","fraction","current","Buying capacity"),
("Log equity growth","ln(equity/10000)","log ratio","episode since inception","Progress from initial cash"),
("Drawdown","1-equity/running peak","fraction","episode running peak","Risk relative to past high"),
("Recent turnover","0.9 prior state + 0.1 current gross turnover","fraction","recursive","Recent trade activity"),
("Recent cost","0.9 prior state + 0.1 current costs/pretrade equity","fraction","recursive","Recent cost drag"),
("Trade age","min(sessions since most recent trade,252)/252","ratio","capped 252","Elapsed time without execution")]
out=[]
def add(name,definition,units,lookback,purpose,norm):
    out.append({"index":len(out)+1,"name":name,"definition":definition,"units_before_normalization":units,
                "lookback":lookback,"normalization":norm,"financial_purpose":purpose})
report=[]
for label,item in inventory().items():
    norm=item["normalizer"]
    if not out:
        for symbol,key in norm["columns"]:
            add(f"{symbol} {key}",*market_fields[key],"Frozen per-field training z-score with population SD")
        for spec in portfolio:add(*spec,"None beyond the stated feature definition")
    model=load_policy(item["path"],item["sha256"])
    actor=sum(p.numel() for p in model.actor.parameters())
    critic=sum(p.numel() for p in model.critic.parameters())
    targets=sum(p.numel() for p in model.critic_target.parameters())
    assert (actor,critic,targets,model.critic.n_quantiles,model.critic.n_critics)==(8204,17566,17566,15,2)
    assert model.top_quantiles_to_drop_per_net==2 and item["reward"]==[.1152814100828903,0.]
    report.append({"name":label,"seed":item["seed"],"actor_parameters":actor,"online_critic_parameters":critic,
                   "target_critic_parameters":targets,"optimized_entropy_scalars":model.log_ent_coef.numel(),
                   "saved_entropy_temperature":float(model.log_ent_coef.exp()),"initial_entropy_configuration":model.ent_coef,
                   "training_decisions":model.num_timesteps,"critic_update_cycles":model._n_updates,
                   "actor_optimizer":type(model.actor.optimizer).__name__,"optimizer_betas":model.actor.optimizer.defaults["betas"],
                   "optimizer_epsilon":model.actor.optimizer.defaults["eps"],"critic_count":model.critic.n_critics,
                   "quantiles_per_critic":model.critic.n_quantiles,"top_dropped_per_critic":model.top_quantiles_to_drop_per_net,
                   "learning_rate":model.learning_rate,"discount_factor":model.gamma,"polyak":model.tau,"batch":model.batch_size,
                   "learning_start":model.learning_starts,"gradient_steps":model.gradient_steps,
                   "train_frequency":model.train_freq.frequency,"target_update_interval":model.target_update_interval,
                   "replay_buffer_size":model.buffer_size,"optimizer_steps_at_actor_checkpoint":model._n_updates,
                   "checkpoint":str(__import__("pathlib").Path(item["path"]).relative_to(ROOT)),"sha256":item["sha256"],
                   "normalizer_sha256":item["normalizer_sha256"]})
assert len(out)==50
csvout(TABLES/"observation-inputs.csv",out)
dump(DATA/"verified-final-model.json",report)
print("Verified 50 input positions and all three frozen TQC policies")
