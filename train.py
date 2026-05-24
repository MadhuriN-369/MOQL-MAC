"""train.py — Training pipeline."""

import os, time
import numpy as np
from env       import (MACEnv, decode_state, E_max, D_max,
                       env_moql, env_soql, env_csma, env_tdma)
from agent     import MOQLMACAgent
from baselines import CSMACAAgent, TDMAAgent, SOQLMACAgent

N_EP   = 600; N_ST = 200; SEED = 42; N_EVAL = 50; N_WARM = 400
LOADS  = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
D_LOAD = 0.5
os.makedirs('results', exist_ok=True)

ENV_FNS = {'moql': env_moql, 'soql': env_soql,
           'csma': env_csma, 'tdma': env_tdma}

def run_ep(agent, env, atype, train=True):
    s = env.reset(); Es,Ds,Als = [],[],[]
    for _ in range(N_ST):
        B,Q,h,I = decode_state(s)
        if atype=='moql': a,k,al = agent.select_action(s,B,Q)
        else:             a=agent.select_action(s,B,Q); k,al=None,0.5
        ns,rv,done,info = env.step(a)
        if train:
            if atype=='moql': agent.update(k,s,a,rv,ns,done)
            elif atype=='soql': agent.update(s,a,rv,ns,done)
        Es.append(info['E'])
        if info['tx'] and info['D']>0: Ds.append(info['D'])
        Als.append(al); s=ns
        if done: break
    return np.array(Es), np.array(Ds) if Ds else np.array([0.]), np.array(Als), len(Es)

def phase1():
    print(f"\n[Phase1] Learning curves ρ={D_LOAD}")
    moql=MOQLMACAgent(SEED); soql=SOQLMACAgent(SEED)
    csma=CSMACAAgent();       tdma=TDMAAgent()
    ags={'moql':moql,'soql':soql,'csma':csma,'tdma':tdma}
    envs={n:ENV_FNS[n](D_LOAD,SEED+i) for i,n in enumerate(ags)}
    rec={n:{'r':[],'E':[],'D':[]} for n in ags}
    atr=None
    for ep in range(N_EP):
        for n,ag in ags.items():
            e,d,a,_ = run_ep(ag,envs[n],n,True)
            r = (0.5*np.clip(-e/E_max,-1,0).mean() +
                 0.5*(np.clip(-d/D_max,-1,0).mean() if d.mean()>0 else 0.))
            rec[n]['r'].append(float(r))
            rec[n]['E'].append(float(e.mean()))
            rec[n]['D'].append(float(d.mean()) if d.mean()>0 else 0.)
        if ep==N_EP-200:
            _,_,atr,_ = run_ep(moql,env_moql(D_LOAD,SEED+77),'moql',False)
        if (ep+1)%150==0:
            print(f"  ep{ep+1:4d} "+" ".join(f"{n}={rec[n]['r'][-1]:.4f}" for n in ags))
    return rec,atr,moql,soql,csma,tdma

def phase2(moql,soql,csma):
    print("\n[Phase2] Pareto front")
    from agent import K
    evs={'moql':env_moql(D_LOAD,9000),'soql':env_soql(D_LOAD,9001),'csma':env_csma(D_LOAD,9002)}
    par={'moql':{'E':[],'D':[]},'soql':{'E':[],'D':[]},'csma':{'E':[],'D':[]}}
    for k in range(K):
        Eb,Db=[],[]
        for _ in range(20):
            s=evs['moql'].reset()
            for _ in range(N_ST):
                a=moql.greedy_action(s,k); s,rv,done,info=evs['moql'].step(a)
                Eb.append(info['E'])
                if info['tx'] and info['D']>0: Db.append(info['D'])
                if done: break
        par['moql']['E'].append(np.mean(Eb)); par['moql']['D'].append(np.mean(Db) if Db else 0.)
    for ag,key in [(soql,'soql'),(csma,'csma')]:
        Eb,Db=[],[]
        for _ in range(20):
            s=evs[key].reset()
            for _ in range(N_ST):
                B,Q,_,_=decode_state(s); a=ag.select_action(s,B,Q)
                s,rv,done,info=evs[key].step(a)
                Eb.append(info['E'])
                if info['tx'] and info['D']>0: Db.append(info['D'])
                if done: break
        par[key]['E'].append(np.mean(Eb)); par[key]['D'].append(np.mean(Db) if Db else 0.)
    return par

def phase3():
    print("\n[Phase3] Per-load sweep")
    ld={n:{'E':[],'D':[],'L':[]} for n in ['moql','soql','csma','tdma']}
    for rho in LOADS:
        print(f"  ρ={rho:.1f}",end=" ",flush=True)
        sr=SEED+int(rho*100)
        moql=MOQLMACAgent(sr); soql=SOQLMACAgent(sr)
        csma=CSMACAAgent();    tdma=TDMAAgent()
        ags={'moql':moql,'soql':soql,'csma':csma,'tdma':tdma}
        envs={n:ENV_FNS[n](rho,sr+i) for i,n in enumerate(ags)}
        for ep in range(N_WARM):
            for n,ag in ags.items(): run_ep(ag,envs[n],n,True)
        for n,ag in ags.items():
            Eb,Db,Lb=[],[],[]
            ev=ENV_FNS[n](rho,sr+999)
            for _ in range(N_EVAL):
                e,d,_,life=run_ep(ag,ev,n,False)
                Eb.append(e.mean()); Db.append(d.mean() if d.mean()>0 else 0.); Lb.append(life)
            ld[n]['E'].append(np.mean(Eb)); ld[n]['D'].append(np.mean(Db)); ld[n]['L'].append(np.mean(Lb))
        print("done")
    return ld

def train_all():
    t0=time.time()
    print("="*55+"\nMOQL-MAC Simulation\n"+"="*55)
    rec,atr,moql,soql,csma,tdma = phase1()
    par = phase2(moql,soql,csma)
    ld  = phase3()
    np.savez('results/metrics.npz',
        **{f'ep_rewards_{n}':np.array(rec[n]['r']) for n in rec},
        **{f'ep_energy_{n}': np.array(rec[n]['E']) for n in rec},
        **{f'ep_delay_{n}':  np.array(rec[n]['D']) for n in rec},
        alpha_trace=atr if atr is not None else np.full(N_ST,0.5),
        **{f'pareto_E_{n}':np.array(par[n]['E']) for n in par},
        **{f'pareto_D_{n}':np.array(par[n]['D']) for n in par},
        offered_loads=np.array(LOADS),
        **{f'load_E_{n}':np.array(ld[n]['E']) for n in ld},
        **{f'load_D_{n}':np.array(ld[n]['D']) for n in ld},
        **{f'load_L_{n}':np.array(ld[n]['L']) for n in ld},
    )
    print(f"\n✓ Done in {(time.time()-t0)/60:.1f} min")

if __name__=='__main__': train_all()