"""Run the FINAL six-state interaction and post hoc permutation tests."""
import os
from pathlib import Path
import pingouin as pg
from statsmodels.stats.multitest import multipletests
from config import TEMPORAL
from records import read
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir


def main():
    temporal_long_all = read(TEMPORAL)
    # PRIMARY TEMPORAL ANALYSIS: PERMUTATION INFERENCE (k = 6, A–F)
    # ================================================================
    # Within-pair omnibus: condition/group × microstate interactions only.
    # Observed ANOVA F is computed from within-recording six-state profiles.
    # eOP: paired sign-flips of subject-level CENTERED difference profiles.
    # Clinical: whole-subject group-label permutations of centered profiles.
    # Within-pair post hocs: six paired or Welch studentized t tests per metric.
    # eOP: sign flips of NULL-CENTERED matched differences (same signs for A–F).
    # Clinical: whole-subject group-label permutations (same labels for A–F).
    # Two-sided post hoc p = (1 + #(|t_perm| >= |t_obs|))/(1+n_perm).
    # Omnibus upper-tail p = (1 + #(F_perm >= F_obs))/(1+n_perm).
    # BH-FDR: FOUR interactions per pain/control pair, and separately TWENTY-FOUR
    # metric x microstate post hoc tests per pair. No GG-based significance.
    # Pre-existing Shapiro/Levene/skewness and residual diagnostics are retained.
    # ================================================================

    N_TEMPORAL_PERM = int(os.environ.get("MICROSTATE_N_PERM", "10000"))
    TEMPORAL_PERM_SEED = int(os.environ.get("MICROSTATE_PERM_SEED", "20261215"))
    if N_TEMPORAL_PERM < 1000:
        raise ValueError("Use at least 1,000 permutations for stable inference; manuscript uses 10,000.")

    cluster_names_target = ["A", "B", "C", "D", "E", "F"]
    temporal_metrics = [
        "GEV (proportion)", "Mean Duration (ms)",
        "Occurrence (per s)", "Time Coverage (%)",
    ]
    comparison_specs = {
        "Cap_vs_Cap-MC": {"pain": "Cap", "control": "Cap-MC", "paired": True},
        "nCBP_vs_nCBP-MC": {"pain": "nCBP", "control": "nCBP-MC", "paired": False},
        "CBPCE_vs_CBPCE-MC": {"pain": "CBPCE", "control": "CBPCE-MC", "paired": False},
        "CBPOE_vs_CBPOE-MC": {"pain": "CBPOE", "control": "CBPOE-MC", "paired": False},
    }

    comparison_dir.mkdir(parents=True, exist_ok=True)
    temporal_anova_df = temporal_long_all.copy()
    temporal_anova_df["Group"] = temporal_anova_df["Group"].astype(str).str.strip()
    temporal_anova_df["subject"] = temporal_anova_df["subject"].astype(str).str.strip()
    temporal_anova_df["Microstate"] = temporal_anova_df["Microstate"].astype(str).str.strip()

    expected_groups = {v[key] for v in comparison_specs.values() for key in ("pain", "control")}
    if set(temporal_anova_df["Group"]) != expected_groups:
        raise ValueError("Expected 8 groups from pooled-k6 backfitting; check group labels.")
    if set(temporal_anova_df["Microstate"]) != set(cluster_names_target):
        raise ValueError("Temporal analysis requires precisely A–F; k=4/5 data cannot be analyzed here.")
    if ("Template" in temporal_anova_df and
            not temporal_anova_df["Template"].eq("pooled_k6").all()):
        raise ValueError("Only common pooled_k6 backfitting is permitted for primary analysis.")
    if temporal_anova_df.duplicated(["Group", "subject", "Microstate"]).any():
        raise ValueError("Duplicate Group × subject × Microstate in temporal data.")
    counts = temporal_anova_df.groupby(["Group", "subject"])["Microstate"].nunique()
    if not counts.eq(6).all():
        raise ValueError("All participant recordings must have 6 microstate observations.")
    for metric in temporal_metrics:
        temporal_anova_df[metric] = pd.to_numeric(temporal_anova_df[metric], errors="raise")
    if not np.isfinite(temporal_anova_df[temporal_metrics].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite temporal metrics detected: inspect missing-data exclusions.")
    temporal_anova_df.to_csv(comparison_dir / "temporal_long_all_for_stats.csv", index=False)


    def _observed_temporal_t(a, b, paired):
        """Signed six-vector of paired or Welch t statistics (pain minus control)."""
        if paired:
            diff = a - b
            numer = diff.mean(axis=0)
            denom = diff.std(axis=0, ddof=1) / np.sqrt(len(diff))
        else:
            numer = a.mean(axis=0) - b.mean(axis=0)
            denom = np.sqrt(a.var(axis=0, ddof=1)/len(a) + b.var(axis=0, ddof=1)/len(b))
        out = np.divide(numer, denom, out=np.full(6, np.nan), where=denom>0)
        if not np.all(np.isfinite(out)):
            raise ValueError("Undefined t statistic: check constant outcome or incomplete data.")
        return out


    def _interaction_F_on_profiles(a, b, paired):
        """Observed interaction F after removing the six-state common main effect.

        Degrees of freedom: paired (5,5(n-1)), independent (5,5(N-2)).
        The reported p-value is empirical, NOT F distribution/GG-corrected.
        """
        C = np.eye(6) - np.ones((6, 6)) / 6
        if paired:
            d = (a-b) @ C
            n = len(d)
            mu = d.mean(axis=0)
            ss_error = np.sum((d-mu)**2)
            F = n * (n-1) * np.sum(mu**2) / ss_error if ss_error > 0 else np.nan
            df2 = 5*(n-1)
        else:
            a0, b0 = a@C, b@C
            n1, n0 = len(a0), len(b0)
            ma, mb = a0.mean(axis=0), b0.mean(axis=0)
            ss_effect = (n1*n0/(n1+n0)) * np.sum((ma-mb)**2)
            ss_error = np.sum((a0-ma)**2) + np.sum((b0-mb)**2)
            F = ss_effect * (n1+n0-2) / ss_error if ss_error > 0 else np.nan
            df2 = 5*(n1+n0-2)
        if not np.isfinite(F):
            raise ValueError("Undefined interaction F; check constant six-state profiles.")
        return float(F), int(df2)


    def _get_pair_metric_arrays(data, pain, control, metric, paired):
        a = data.loc[data.Group.eq(pain)].pivot(index="subject", columns="Microstate",values=metric).reindex(columns=cluster_names_target)
        b = data.loc[data.Group.eq(control)].pivot(index="subject", columns="Microstate",values=metric).reindex(columns=cluster_names_target)
        if paired:
            shared = a.index.intersection(b.index)
            if len(shared) < 3:
                raise ValueError(f"Insufficient paired observations for {metric}.")
            x, y = a.loc[shared].to_numpy(float), b.loc[shared].to_numpy(float)
        else:
            x, y = a.to_numpy(float), b.to_numpy(float)
        if min(len(x),len(y)) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Invalid or incomplete data: {pain} vs {control}, {metric}.")
        return x, y


    omnibus_rows, posthoc_rows = [], []
    for pair_index, (comparison, spec) in enumerate(comparison_specs.items()):
        pain, control, paired = spec["pain"], spec["control"], spec["paired"]
        for metric_index, metric in enumerate(temporal_metrics):
            x, y = _get_pair_metric_arrays(temporal_anova_df, pain, control, metric, paired)
            F_obs, df2 = _interaction_F_on_profiles(x,y,paired)
            t_obs = _observed_temporal_t(x,y,paired)
            n1, n0 = len(x), len(y)
            df_t = (n1-1) if paired else (x.var(axis=0,ddof=1)/n1+y.var(axis=0,ddof=1)/n0)**2 / (
                (x.var(axis=0,ddof=1)/n1)**2/(n1-1)+(y.var(axis=0,ddof=1)/n0)**2/(n0-1))
            C = np.eye(6) - np.ones((6,6))/6
            rng = np.random.default_rng(np.random.SeedSequence([TEMPORAL_PERM_SEED,pair_index,metric_index]))
            exceed_F = 0
            exceed_t = np.zeros(6,dtype=int)
            if paired:
                d = x-y
                # Remove all-state condition main effect within each participant.
                profile = d@C
                centered_profile = profile-profile.mean(axis=0,keepdims=True)
                null_centered_d = d-d.mean(axis=0,keepdims=True)
                for start in range(0,N_TEMPORAL_PERM,128):
                    chunk=min(128,N_TEMPORAL_PERM-start)
                    sign = rng.choice([-1.,1.],size=(chunk,n1,1))
                    dp=centered_profile[None,:,:]*sign
                    mu=dp.mean(axis=1)
                    den_F=np.sum((dp-mu[:,None,:])**2,axis=(1,2))
                    F_perm=np.divide(n1*(n1-1)*np.sum(mu**2,axis=1),den_F,
                                     out=np.zeros(chunk),where=den_F>0)
                    exceed_F+=int(np.sum(F_perm>=F_obs-1e-12))
                    dt=null_centered_d[None,:,:]*sign
                    ts_num=dt.mean(axis=1)
                    ts_den=dt.std(axis=1,ddof=1)/np.sqrt(n1)
                    t_perm=np.divide(ts_num,ts_den,out=np.zeros_like(ts_num),where=ts_den>0)
                    exceed_t+=np.count_nonzero(np.abs(t_perm)>=np.abs(t_obs)[None,:]-1e-12,axis=0)
            else:
                # Whole 6-state profile stays intact when permuting group labels.
                raw_pool=np.concatenate([x,y],axis=0)
                for start in range(0,N_TEMPORAL_PERM,128):
                    chunk=min(128,N_TEMPORAL_PERM-start)
                    perm_indices=np.argsort(rng.random((chunk,n1+n0)),axis=1)
                    a=raw_pool[perm_indices[:,:n1],:]
                    b=raw_pool[perm_indices[:,n1:],:]
                    numer=a.mean(axis=1)-b.mean(axis=1)
                    den=np.sqrt(a.var(axis=1,ddof=1)/n1+b.var(axis=1,ddof=1)/n0)
                    t_perm=np.divide(numer,den,out=np.zeros_like(numer),where=den>0)
                    exceed_t+=np.count_nonzero(np.abs(t_perm)>=np.abs(t_obs)[None,:]-1e-12,axis=0)
                    a0=a-a.mean(axis=2,keepdims=True)
                    b0=b-b.mean(axis=2,keepdims=True)
                    ma=a0.mean(axis=1); mb=b0.mean(axis=1)
                    SS_eff=(n1*n0/(n1+n0))*np.sum((ma-mb)**2,axis=1)
                    SS_err=np.sum((a0-ma[:,None,:])**2,axis=(1,2))+np.sum((b0-mb[:,None,:])**2,axis=(1,2))
                    F_perm=np.divide(SS_eff*(n1+n0-2),SS_err,out=np.zeros(chunk),where=SS_err>0)
                    exceed_F+=int(np.count_nonzero(F_perm>=F_obs-1e-12))
            pF=(1+exceed_F)/(N_TEMPORAL_PERM+1)
            pt=(1+exceed_t)/(N_TEMPORAL_PERM+1)
            # Descriptive generalized eta-squared only: NO parametric P-values.
            # This does not affect empirical permutation significance.
            data_for_etas=temporal_anova_df.loc[temporal_anova_df.Group.isin([pain,control]),
                                               ["Group","subject","Microstate",metric]].copy()
            if paired:
                data_for_etas=data_for_etas.loc[
                    data_for_etas["subject"].isin(
                        temporal_anova_df.loc[temporal_anova_df.Group.eq(pain),"subject"].unique()
                    ) & data_for_etas["subject"].isin(
                        temporal_anova_df.loc[temporal_anova_df.Group.eq(control),"subject"].unique()
                    )]
                data_for_etas["Condition"]=data_for_etas["Group"].map({pain:"Pain",control:"Control"})
                model=pg.rm_anova(data=data_for_etas,dv=metric,within=["Condition","Microstate"],
                                  subject="subject",detailed=True,correction=False,effsize="ng2")
                interaction=model.loc[model["Source"].astype(str).str.contains("Condition.*Microstate")]
            else:
                data_for_etas["Subject_Model"]=data_for_etas["Group"].astype(str)+"_"+data_for_etas["subject"].astype(str)
                model=pg.mixed_anova(data=data_for_etas,dv=metric,within="Microstate",between="Group",
                                    subject="Subject_Model",correction=False,effsize="ng2")
                interaction=model.loc[model["Source"].astype(str).eq("Interaction")]
            if len(interaction)!=1 or "ng2" not in interaction.columns:
                raise ValueError(f"Cannot retrieve descriptive generalized eta squared: {comparison}, {metric}")
            eta_g2=float(interaction.iloc[0]["ng2"])
            # Primary: only interaction tests, 4 tests per pair.
            omnibus_rows.append({"Comparison":comparison,"Metric":metric,
                                 "Source":"Condition * Microstate" if paired else "Interaction",
                                 "Model":"permutation_rm_interaction" if paired else "permutation_mixed_interaction",
                                 "F":F_obs,"DF1_final":5,"DF2_final":df2,"ng2":eta_g2,
                                 "n_pain":n1,"n_control":n0,"n_perm":N_TEMPORAL_PERM,
                                 "p_value":pF,"p_perm":pF,
                                 "P_provenance":"empirical_permutation"})
            for state_index,state in enumerate(cluster_names_target):
                posthoc_rows.append({"Comparison":comparison,"Metric":metric,"Microstate":state,
                                     "Test":"paired_signflip_permutation" if paired else "Welch_studentized_label_permutation",
                                     "n_pain":n1,"n_control":n0,"n_paired":n1 if paired else np.nan,
                                     "mean_pain":float(x[:,state_index].mean()),
                                     "mean_control":float(y[:,state_index].mean()),
                                     "mean_diff_pain_minus_control":float(x[:,state_index].mean()-y[:,state_index].mean()),
                                     "t_value":float(t_obs[state_index]),"dof":float(df_t[state_index]) if not paired else float(df_t),
                                     "n_perm":N_TEMPORAL_PERM,"p_value":float(pt[state_index]),
                                     "p_perm":float(pt[state_index]),
                                     "P_provenance":"empirical_permutation"})
        print(f"[TEMPORAL PERM] {comparison}: completed four metrics × six microstates")

    omnibus_df=pd.DataFrame(omnibus_rows)
    posthoc_df=pd.DataFrame(posthoc_rows)
    if len(omnibus_df)!=16 or len(posthoc_df)!=96:
        raise ValueError(f"Missing tests: {len(omnibus_df)} omnibus, {len(posthoc_df)} post hoc; expected 16/96.")
    omnibus_df["p_corrected"]=np.nan
    posthoc_df["p_corrected"]=np.nan
    for comparison in comparison_specs:
        oi=omnibus_df["Comparison"].eq(comparison)
        pi=posthoc_df["Comparison"].eq(comparison)
        omnibus_df.loc[oi,"p_corrected"]=multipletests(omnibus_df.loc[oi,"p_perm"],method="fdr_bh")[1]
        posthoc_df.loc[pi,"p_corrected"]=multipletests(posthoc_df.loc[pi,"p_perm"],method="fdr_bh")[1]
    omnibus_df["sig_corrected"]=(omnibus_df["p_corrected"]<.05).astype(int)
    posthoc_df["sig_corrected"]=(posthoc_df["p_corrected"]<.05).astype(int)
    omnibus_df["Significant"]=np.where(omnibus_df["sig_corrected"].eq(1),"Yes (corrected)","No")
    posthoc_df["Significant"]=np.where(posthoc_df["sig_corrected"].eq(1),"Yes (corrected)","No")
    omnibus_df.to_csv(comparison_dir/"NHST_temporal_omnibus.csv",index=False)
    posthoc_df.to_csv(comparison_dir/"NHST_temporal_posthoc.csv",index=False)
    print("[TEMPORAL PERM] BH-FDR: 4 omnibus interactions and 24 post hoc tests per comparison.")


if __name__ == "__main__":
    main()
