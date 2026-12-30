from deep import *
if __name__=='__main__':
    xs,ys=load()
    X=[torch.from_numpy(x).to(device) for x in xs]
    Y=[torch.from_numpy(y).long().to(device) for y in ys]
    for seed in SEEDS:
        for h in H:
            for mode in ('AD','base','D'):
                run(h,mode,seed,X,Y)
        net=Net().to(device)
        net.load_state_dict(torch.load(M/f'AD_10_{seed}.pt',map_location=device,weights_only=True))
        val=infer(net,encode(X[1],10,'AD')).softmax(1).amax(1)
        np.save(R/f'val_conf_{seed}.npy',val.cpu().numpy())
