Project 2 Proposal

By Diego Chiang, Skye Iley, Vinicius Clemente de Sousa Reis, Riddhimaan Senapati

# What general problem does the project address?

This project will extend Kalypso to execute queries over multiple independent vLLM workers, allowing semantic-operators to run concurrently across multiple workers. The main problem with the current approach is that Kalypso currently uses one vLLM worker, which makes it slow for large tables particularly in a multi-GPU setup, where we currently have to divide the data manually rather than it being done automatically by Kalypso. Making Kalypso multi-worker will also help spur general adoption of the project across academia and research.

# Limitations of existing solutions

The current vLLM model already supports several parallel execution strategies, including Data Parallelism but lacks dynamic, fine-grained scheduling tailored for multi-stage pipelines, also,  current Kalypso tracks VRAM and execution state for only one worker. Its scheduler, memory estimator, and monitors (KV/Deadlock) are inherently single-node centric. One naive solution is  placing a traditional Load Balancer across multiple workers, but it cannot route requests based on distributed Prefix KV Cache affinity, wasting computation on redundant prefills. Furthermore, it lacks real-time visibility into each worker's actual VRAM usage and stage-level buffer status, risking OOM and execution bottlenecks. To fully leverage distributed capacity, Kalypso requires a centralized global cluster state, a multi-strategy scheduler with distributed memory estimation, and dynamic multi-worker task dispatching.

#  Proposed Approach

Our approach will start with a script that starts up multiple processes: 2 or more worker processes that will each host their own vLLM instance, and 1 for the main Kalypso logic, as well as our additions that handle the coordinator, worker abstractions. 

To implement the proposed solution we will add a new architecture component called the coordinator, between ops and executor. Coordinator  will be responsible for selecting the executor as shown in the image below (adapted from the original architecture figure in the Kalypso paper)

![][image1.png]

The coordinator will, based on the current scheduling approach (described below), asynchronously send requests to the parallel worker instances (through their respective executors), and receive their outputs to be combined for the next step in the query.

Individual worker processes will handle the logic for measuring and logging utilization, latency, and throughput. Workers will stay up until the session finished and then be torn down. If we are running experiments, we aggregate and/or visualize the per-worker logs.

In order to extend Kalypso to  support multiple workers, we will need to make the following modifications:

* During startup, calculate the KV memory capacity, based on multiple workers.  
* Consider other potential necessary modifications to the KV Memory monitor.  
* Modify the deadlock monitor to handle monitoring multiple workers.  
* Initially we think that the current scheduler rebalance logic should be able to handle more workers, since the logic is based on the stage’s budget, but we will continue to evaluate and make modifications if necessary.

## Round robin

The first approach will be Round Robin and will serve as the baseline.

For n workers, admitted prompts will be assigned cyclically: 

r1 → w1, 

r2 → w2, 

r3 → w3, 

r4 → w1.

Round Robin does not consider request size, request estimation, current worker load, or KV- cache locality. Its purpose is to establish how much benefit can be obtained from simply distributing requests across multiple workers. 

Round robin coordinator code will be very simple and will provide the first fully functioning version of multi-worker Kalypso.

The big picture of the implementation is:

- During leader startup the  KV memory monitor will set the capacity as ( current\_capacity \* (number\_of\_workers \+ 1 ).  
- Create a new Coordination interface that selects the executor using a round robin logic.  
- Add a new executor implementation  to call vLLM remotely  
- Initial setup to run and benchmark the project.

We expect this approach to be not optimal since we are missing a lot of optimization opportunities, but we could compare this solution against Kalypso with just one worker and we will leverage the architecture components of this approach to implement the other solutions.

## Partition by task

The main optimization proposed by kalypso is to provide an interface which clients can provide a Semantic query operators  as user-defined functions (UDFs) so kalypso use this interface to create a plan that organize the request in  Pipeline, Stages, Operators and create Tasks for each stages these tasks will be managed by the scheduler that add to the queue based in the KV cache budget.

To improve the KV cache reuse one that is the main improvement  proposed by kalypso, a

Simple improvement to the round robin solution is to route using the hash of the task\_id.   Meaning that request from the same task\_id will go to the same worker

The implementation summary of this solution to add new coordinator that selects the executor using task\_id

## Cost-aware scheduling

While the original Kalypso platform includes a cost-aware scheduling algorithm that estimates LLM token output sizes to optimize single-target placements, expanding the architecture to multi-worker execution introduces critical new requirements. In a distributed setting, the cost-aware coordinator must move beyond simple per-request output estimation; it must dynamically evaluate real-time cluster capacity, inter-worker transfer overheads, and worker-level VRAM utilization across a distributed node pool. Furthermore, the scheduler must trigger dynamic rebalancing when bottlenecks occur, ensuring globally optimal, low-latency execution

This is our general idea of the Cost calculation:  A \* input token \+ B \* Estimation of output token (where A and B are variable that we can adjust)

# Implementation challenges: what is hard?

1 \- How should we communicate the information with workers? 

2 \-  What should the global work coordinator look like? And how should it divide work among workers to ensure that we are making sufficient use of multiple workers while still allowing KV cache sharing within a single worker for pipeline operators?

3 \- Being able to run vLLM and/or models with meaningful output accuracy locally (we don’t have external GPUs) in order to see if our code is actually working. As in: how do we differentiate between results that are failing/making no sense because we’re using a weak model or we lack the system resources to run our code, versus results that fail/make no sense because our code is faulty?

4- How to avoid blocking behaviour when one worker is finished but others are running?

5 \- How do we leverage current code architecture instead of redesigning a new one?

6- How do we adaptively update cost estimates during the cost-aware scheduling when aggregating information across multiple workers?

7-How do we handle deadlock monitoring with multiple workers?

# Evaluation criteria: how will project success be measured?

DataSet: [https://drive.google.com/drive/u/0/folders/1N2UvdBGyHPgq5FjdA\_FDtCegItCdC8pd](https://drive.google.com/drive/u/0/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd) 

We will run the benchmarks against the benchmarks defined in the paper for the FEVER, MEDEC, BioDEX, ContractNLI datasets and project success would be determined by a complete working solution making use of multiple vLLM workers and experiments that compare that system to the existing Kalypso implementation. The final project will include support for multi-worker execution of semantic filters and joins, pipelined execution across multiple semantic operators, instrumentation for per-worker queues, utilization, latency, and throughput along with a worker abstraction for independent vLLM instances, asynchronous multi-worker request execution. 

We will also run experiments that compare between different scheduling logic options and project success will be measured on demonstrating completion of the experiments and analysis of the experimental results.

# Milestones:

## Milestone 1 — Oct 7:  

\- D.C General skeleton/structure of the centralized coordinator can serve with different strategies  
\-  R.S-Code skeleton/structure for worker abstraction representing independent vLLM instances that handles per-worker queues, utilization, latency, and throughput as well as logging.  
\- S.I. Code to handle 2 parallel running instances of vLLM and run the pre-existing benchmarks (subset if full benchmarks are too resource-intensive / slow). Deliverable is screenshots or text from logs showing both running simultaneously.  
\- V.R Round Robin Scheduling runs in our coordinator. Deliverable is code output/logs demonstrating the scheduling process, as well as the code itself.

## Milestone 2 — Oct 21:

\- R.S-Code skeleton/structure and detailed plan for cost-aware scheduling  
\- D.C Code skeleton & plan for how to switch between different scheduling approaches  
\- R.S-Worker abstraction fully represents & handles behavior of vLLM instances (per-worker queues, utilization, latency, and throughput). Deliverable is code output/logs showing behavior of individual worker abstraction with a given input, as well as the code itself.  
\- S.I. Coordinator is partially or mostly integrated with worker abstractions / actual running vLLM instances. Deliverable is showing the coordinator correctly sends scheduled data in the correct format for worker input.  
\- S.I. Partially or mostly complete code for running parallel filter/join operations  
\- V.R Implement manager code for overall memory for multi workers (Pinning and Deadlock)

## Milestone 3 — Nov 4: Intermediate Milestone

\- S.I. Coordinator integration with workers. Deliverable would be logs showing the coordinator sending work to a worker abstraction and the worker abstraction outputting a response.  
\- V.R Coordinator implemented for all solutions ( robin & cost-aware  & Partition by task).  Deliverable is code and logs showing the schedule process for both.  
\- D.C Coordinator can correctly switch between different scheduling approaches (and/or run both sequentially, this is important for our comparisons). Deliverable would be code \+ logs  
\-R.S \-System fully handles complex operations (joins/filters). Deliverable would be code and logs demonstrating the system running those operations on benchmarks.

## Milestone 4 — Nov 18: 

\- V.R & D.C Experiment(s) comparing different scheduling options designed and code partially or mostly complete. Deliverable is an experiment planning document and code.  
\- S.I. Experiment comparing multi-worker vs original Kalypso designed and code partially or mostly complete. Deliverable is an experiment planning document and code.  
\- R.S-Experiment comparing pipeline options: materializing each intermediate relation before starting the next operator, pipelined execution on a single worker, and pipelined execution across multiple workers. Deliverable is an experiment planning document and code.  
\- D.C Try to add a new approach like affinity. The Deliverable should be code+logs
