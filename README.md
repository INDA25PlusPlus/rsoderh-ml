# rsoderh-ml

Here is my neural network, but unfortunately it doesn't really work. When training the biasses just trend to very negative values resulting in the network just outputing zero for all inputs.

It came out to an accuracy of just over 10%, which is _slightly_ better than random guessing. 😎

There is an interactive playground where you can see the outputs of individual images in the training set. You can run it with

```shell
cargo run --release
```
(Make sure to run it while in the project root directory, as it loads the "assets/models/*.json" files.)

If you want to see the training process you can run

```shell
cargo run --release -- --train
```

It will also ask you which model you want to load, since I had the ambitions to make multiple iterations, but I of course never got past the first version, so there is only one model...
