from jet_tools import FormJets, Components, InputTools, CompareClusters, CompareDatasets, FormJetInputs, RemovePileup, MassPeaks
import traceback
import jet_tools
import time
import csv
import cProfile
import tabulate
import os
import numpy as np
import multiprocessing
import itertools

# parallel processing  -------------------------------------------

def worker(*args, **kwargs):
    """
    Runs a worker, with profiling.
    Same inputs as _worker, see _worker's docstring.
    """
    if args:
        eventWise_path = args[0]
    else:
        eventWise_path = kwargs['eventWise_path']
    profiling_path = eventWise_path.replace(
        Components.EventWise.FILE_EXTENTION, '.prof')
    cProfile.runctx("_worker(*args, **kwargs)",
                    globals(), locals(), profiling_path)


def finished_marker_path(eventWise_path, function_name):
    dir_name, file_name = os.path.split(eventWise_path)
    finished_file = os.path.join(dir_name,
                                 file_name.split('.', 1)[0]
                                 + "_finished_" + function_name)
    return finished_file


def mark_finished(eventWise_path, function_name):
    # create a file that signifies this has finished
    finished_file = finished_marker_path(eventWise_path, function_name)
    open(finished_file, 'w').close()  # same as touch


def eraise_finished_marks(eventWise_paths, function_name):
    for path in eventWise_paths:
        problem = finished_marker_path(path, function_name)
        if os.path.exists(problem):
            os.remove(problem)


def check_finished(eventWise_paths, function_name):
    finished = np.fromiter(
        (os.path.exists(finished_marker_path(path, function_name))
         for path in eventWise_paths),
        dtype=bool)
    return finished


def may_continue_running(run_condition):
    if run_condition == 'continue':
        return os.path.exists('continue')
    elif isinstance(run_condition, (int, float)):
        return time.time() < run_condition
    else:
        raise NotImplementedError(
            f"Don't recognise run condition {run_condition}")


def _worker(eventWise_path, run_condition, function,
            *function_args, **function_kwargs):
    """
    A worker to cluster jets in one process.
    Not thread safe with respect to the eventWise file,
    the eventWise file should be unique to this worker,
    if multiple workers are needed the eventWise file needs to
    be split ahead of time.

    Parameters
    ----------
    eventWise_path : str
        File path the the eventWise file that data
        should be read and written to.
    run_condition: str, int or float
        If run condition is the string "continue"
        the worker will continue clustering so long
        as a file called continue is in the same directory.
        If the run condition is a float or an int
        then the cluster algorithm will continur for the
        number of seconds equal to this number.
    function : str or callable
    function_args : list
    function_kwargs : dict
    
    """
    print(f"Beginning call to {function.__name__} with {eventWise_path}")
    eventWise = Components.EventWise.from_file(eventWise_path)
    finished = False
    while may_continue_running(run_condition) and not finished:
        try:
            finished = function(eventWise, *function_args,
                                **function_kwargs)
        except Exception as e:
            print(f"Error when calling {function.__name__} " +
                  f"with {eventWise_path} message;\n {e}")
            print(traceback.format_exc())
            return False
    if not finished:
        message = f"Didn't finish calls to {function.__name__} "
        message += f"with {eventWise_path} "
        message += f"and {function_args}, {function_kwargs}"
        if isinstance(run_condition, (int, float)):
            message += "\nRan out of time"
            message += f"\ntime {time.time()} > end time {run_condition}"
        print(message)
    else:
        mark_finished(eventWise_path, function.__name__)
        print(f"Call to {function.__name__} with " +
              f"{eventWise_path} returned {finished}")


def find_representative_column(eventWise):
    for name in ["JetInputs_Energy", "Px"]:
        if name in eventWise.columns:
            return name


def find_fragments(eventWise_path):
    file_suffix = Components.EventWise.FILE_EXTENTION
    fragment_dir = eventWise_path.replace(file_suffix, "_fragment")
    if os.path.exists(fragment_dir):
        fragments = [os.path.join(fragment_dir, name)
                     for name in os.listdir(fragment_dir)
                     if name.endswith(file_suffix)]
    else:
        fragments = False
    return fragments


def make_n_working_fragments(eventWise_path, n_fragments, jet_name):
    """
    Make n unfinished fragments, recombining
    and splitting the unfinished components as needed.
    Normally for multithreaded processing.

    Parameters
    ----------
    eventWise_path : str
        path to the dataset to be split, can be 
        an parquet file, or a directory containgin a number of parquet files
    n_fragments : int
        number of fragemtns required.
    jet_name : str
        prefix of the jet variables being wored on in the file

    Returns
    -------
    state : bool of list of str
        is everything is finished returns True
        else returns a list of paths to the unfinihed fragments
    """
    # if an parquet file is given, and a progress directory exists, change to that
    file_suffix = Components.EventWise.FILE_EXTENTION
    if (eventWise_path.endswith(file_suffix) and 
            os.path.exists(eventWise_path[:-len(file_suffix)]+"_progress")):
        #print("This parquet has already been split into progress")
        eventWise_path = eventWise_path[:-len(file_suffix)]+"_progress"
        # inside this directory, whatever is called progress1 is the thing we want
        # becuase that is the unfinished part
        unfinished_part = next(name for name in os.listdir(eventWise_path)
                               if 'progress1' in name)
        eventWise_path = os.path.join(eventWise_path, unfinished_part)
    # same logic to fragment
    fragments = find_fragments(eventWise_path)
    if fragments:
        #print("This parquet has already been split into fragments")
        eventWise_path = os.path.split(fragments[0])[0]
    if not eventWise_path.endswith(file_suffix):  # this is probably a dir name
        if not os.path.isdir(eventWise_path):
            raise FileNotFoundError(f"eventWise_path {eventWise_path} is neither a directory name not the path to an eventWise")
        # remove a joined component if it exists
        in_eventWise_path = os.listdir(eventWise_path)
        # if it has alredy been joined erase that
        try:
            joined_name = next(name for name in in_eventWise_path
                               if name.endswith("joined" + file_suffix))
            os.remove(os.path.join(eventWise_path, joined_name))
            print("Removed previous joined component")
        except (StopIteration, OSError) as e:
            pass
        #print(f"{eventWise_path} appears to be directory")
        # if it's a directory look for subdirectories whos name starts with the directory name
        # these indicate existing splits
        leaf_dir = os.path.split(eventWise_path)[-1]
        sub_dir = [name for name in os.listdir(eventWise_path)
                   if name.startswith(leaf_dir) and
                   os.path.isdir(os.path.join(eventWise_path, name))]
        while sub_dir:
            #print(f"Entering {sub_dir[0]}")
            eventWise_path = os.path.join(sub_dir[0])
            sub_dir = [name for name in os.listdir(eventWise_path)
                       if name.startswith(sub_dir[0]) and
                       os.path.isdir(os.path.join(eventWise_path, name))]
        existing_fragments = [name for name in os.listdir(eventWise_path)
                              if name.endswith(file_suffix)]
        if len(existing_fragments) == 0:
            raise FileNotFoundError(f"Directory {eventWise_path} has no eventWise file in")
        elif len(existing_fragments) == 1:
            #print("Path contains one eventWise")
            eventWise_path = os.path.join(eventWise_path,
                                          existing_fragments[0])
        elif len(existing_fragments) == n_fragments:
            #print("Path already contains correct number of eventWise. (may be semicomplete)")
            # the correct number of fragments already exists
            all_paths = [os.path.join(eventWise_path, fragment) for fragment
                         in existing_fragments]
            return all_paths
        else:  #there are a number of fragments, not equal to the desired number
            print(f"Path contains {len(existing_fragments)} eventWise.")
            print("Extracting unfinished components")
            unfinished_fragments = []
            finished_fragments = []
            jet_components = None
            col_name = None
            for fragment in existing_fragments:
                fragment_path = os.path.join(eventWise_path, fragment)
                ew_fragment = Components.EventWise.from_file(fragment_path)
                if col_name is None:
                    col_name = find_representative_column(ew_fragment)
                if jet_components is None:
                    jet_components = [name for name in ew_fragment.columns
                                      if name.startswith(jet_name)]
                finished_path, unfinished_path = \
                    ew_fragment.split_unfinished(col_name, jet_components)
                if unfinished_path is not None:
                    unfinished_fragments.append(unfinished_path)
                if finished_path is not None:
                    finished_fragments.append(finished_path)
            if len(unfinished_fragments) == 0:
                print("Everthing is finished")
                # there should nowbe finished fragments
                if len(finished_fragments) > 1:
                    finished_path = Components.EventWise.combine(eventWise_path, "finished_" + jet_name,
                                                                 fragments=finished_fragments, del_fragments=True)
                return True
            # merge both collections and move them back up a layer
            eventWise_path = eventWise_path.rstrip(os.sep)
            new_path = os.sep.join(eventWise_path.split(os.sep)[:-1])
            #print("Creating collective finished and unfinished parts")
            if len(finished_fragments) > 0:
                finished = Components.EventWise.combine(eventWise_path, "finished_" + jet_name,
                                                        fragments=finished_fragments, del_fragments=True)
                os.rename(os.path.join(eventWise_path, finished.file_name),
                          os.path.join(new_path, finished.file_name).replace('_joined', ''))
            unfinished = Components.EventWise.combine(eventWise_path, "remaning_"+jet_name, 
                                                      fragments=unfinished_fragments, del_fragments=True)
            os.rename(os.path.join(eventWise_path, unfinished.file_name),
                      os.path.join(new_path, unfinished.file_name).replace('_joined', ''))
            unfinished.file_name = unfinished.file_name.replace("_joined", "")
            # then remove the old directory
            os.rmdir(eventWise_path)
            eventWise_path = os.path.join(new_path, unfinished.file_name)
    # if this point is reached all the valid events are in one eventwise at eventWise_path 
    #print(f"In possesion of one eventWise object at {eventWise_path}")
    eventWise = Components.EventWise.from_file(eventWise_path)
    col_name = find_representative_column(eventWise)
    # check if the jet is in the eventWise
    if jet_name is None:
        unfinished_path = None
    else:
        jet_components = [name for name in eventWise.columns if name.startswith(jet_name)]
        unfinished_path = None
        if len(jet_components) > 0:
            print(f"eventWise at {eventWise_path} is partially completed, seperating completed component")
            finished_path, unfinished_path = \
                eventWise.split_unfinished(col_name, jet_components)
            if unfinished_path is None:
                print("Everything is finished")
                return True
            eventWise = Components.EventWise.from_file(unfinished_path)
    #print("Fragmenting eventwise")
    all_paths = eventWise.fragment(col_name, n_fragments=n_fragments)
    if unfinished_path is not None:
        # get rid of the unfishied part becuase it exists in the fragments already
        os.remove(unfinished_path)
    return all_paths


# spltting and rejoining eventWises------------------------------------

def generate_pool(eventWise_path, function, function_args,
                  function_kwargs=None, jet_name=None,
                  leave_one_free=True, end_time=None):
    """
    Split the input file and create a pool of workers each with their own process
    to cluster the required jets on the split input file.

    Parameters
    ----------
    eventWise_path : str
        path to the dataset to be split, can be 
        an parquet file, or a directory containgin a number of parquet files
    jet_class : str or callable
        The algorithm to do the clustering.
        If it's a string it is the algorithms name
        in the module FormJets
    jet_params : dict
        Dictionary of parameters to be given to the
        clustering algorithm.
    jet_name : str
        prefix of the jet variables being worked on in the file
    leave_one_free : bool
        should one core be left free so the computer remains responsive?
        (Default value = False)
    end_time : int or float
        max time to run the processes for
        if None and no continue file exists
        then the user will be asked to give a number
         (Default value = None)

    Returns
    -------
    : bool
        Did all the jobs run without stalling
    
    """
    # decide on a stop condition
    if end_time is not None:
        run_condition = end_time
    elif os.path.exists('continue'):
        run_condition = 'continue'
    else:
        if InputTools.yesNo_question("Would you like to do a time based run? "):
            run_time = InputTools.get_time("How long should it run?")
            stop_time = time.time() + run_time
            run_condition = stop_time
        elif InputTools.yesNo_question("Would you like to create a continue file?"
                                       +" (be sure you can delete it while the"
                                       +" program is running!) "):
            open('continue', 'w').close()
            run_condition = 'continue'
        else:
            return
    # work out how many threads
    # cap this out at 9, you can't have more than 9 tasks on the serial parition
    n_threads = min(multiprocessing.cpu_count()-leave_one_free, 9)
    if n_threads < 1:
        n_threads = 1
    if isinstance(eventWise_path, list):
        all_paths = eventWise_path
    else:
        all_paths = make_n_working_fragments(eventWise_path,
                                             n_threads, jet_name)
    all_paths = np.array(all_paths)
    n_threads = min(n_threads, len(all_paths))
    #print("Running on {} threads".format(n_threads))
    job_list = []
    if function_kwargs is None:
        function_kwargs = {}
    max_attempts = 10
    attempt = 1
    # be sure to start with a state of nothing finished
    unfinished = np.ones(len(all_paths), dtype=bool)
    eraise_finished_marks(all_paths, function.__name__)
    if end_time is None:
        wait_time = 60*60*12  # over ambitious....
        # no specified end time, means wait half a day
    while (np.any(unfinished) and attempt <= max_attempts
           and may_continue_running(run_condition)):
        # now each segment makes a worker
        for path in all_paths[unfinished]:
            args = [path, run_condition, function] + function_args
            job = multiprocessing.Process(target=_worker, args=args,
                                          kwargs=function_kwargs)
            job.start()
            job_list.append(job)
        for job in job_list:
            if end_time is not None:
                wait_time = end_time - time.time()
            job.join(wait_time)
        unfinished = ~check_finished(all_paths, function.__name__)
        if np.any(unfinished):
            print(f"Attempt {attempt} at {function.__name__} failed" +
                  f" problems in {all_paths[unfinished]}")
            attempt += 1
    if np.any(unfinished):
        raise RuntimeError(f"All {attempt} attempts at " +
                           f"{function.__name__} failed, " +
                           f" problems in {all_paths[unfinished]}")
    # check they all stopped
    stalled = [job.is_alive() for job in job_list]
    if np.any(stalled):
        # stop everything
        for job in job_list:
            job.terminate()
            job.join()
        remove_partial(all_paths, jet_name)
        print(f"Problem in {sum(stalled)} out of {len(stalled)} threads")
        with open("problem_function_params.log", 'a') as log_file:
            log_file.write(f"eventWise={all_paths}\nargs={function_args}\n" +
                           f"kwargs={function_kwargs}\n\n")
        return False
    print("All processes ended")
    return True


# prevents stalled jets from causing issues
def remove_partial(all_paths, expected_length=None):
    """
    Remove a jet from all specified paths, optimising for the case
    where this jet may not exist in many of the jets.

    Parameters
    ----------
    all_paths : list of str
        list of fiel name sof the eventWise datasets
    expected_length : int
        the number of events that should exist
    
    """
    if isinstance(all_paths, str):
        all_paths = [all_paths]
    for ew_name in all_paths:
        ew = Components.EventWise.from_file(ew_name)
        length = len(ew.Event_n)
        if expected_length:
            assert length == expected_length
        jets = FormJets.get_jet_names(ew)
        too_short = [name + '_' for name in jets
                     if len(getattr(ew, name + "_Label")) < length]
        for name in too_short:
            ew.remove_prefix(name)
        ew.write()


def recombine_eventWise(eventWise_path):
    """
    Function to recombine processed fragments of an eventWise
    that has been split, while avoiding accidentally combining with
    a proeviously combined component.

    Parameters
    ----------
    eventWise_path : str
        path to the eventWise that was split previously

    Returns
    -------
    new_eventWise : EventWise
        the combined processed dataset
    
    """
    file_suffix = Components.EventWise.FILE_EXTENTION
    split_dir = eventWise_path[:-len(file_suffix)]+"_fragment"
    if not os.path.exists(split_dir):
        return Components.EventWise.from_file(eventWise_path)
    in_split_dir = os.listdir(split_dir)
    # if it has alredy been joined erase that
    try:
        joined_name = next(name for name in in_split_dir
                           if name.endswith("joined" + file_suffix))
        os.remove(os.path.join(split_dir, joined_name))
    except (StopIteration, OSError) as e:
        pass
    base_name = os.path.split(eventWise_path)[1].split(".")[0]
    new_eventWise = Components.EventWise.combine(split_dir, base_name)
    return new_eventWise


# jet inputs --------------------------------------------------------

def jetInputs_finished(eventWise):
    if "JetInputs_SourceIdx" not in eventWise.columns:
        return False
    eventWise.selected_event = None
    finished = len(eventWise.Px) == len(eventWise.JetInputs_SourceIdx)
    print(f"{eventWise.file_name}, len(Px) = {len(eventWise.Px)}," +
          f"len(JetInputs) = {len(eventWise.JetInputs_SourceIdx)}")
    return finished


def batch_jetInputs(eventWise, batch_size):
    if jetInputs_finished(eventWise):
        return True
    finished = FormJetInputs.create_jetInputs(eventWise,
                                              batch_length=batch_size,
                                              silent=True)
    if finished:
        assert jetInputs_finished(eventWise)
    return finished


def run_jetInputs(eventWise_path, end_time):
    batch_size = 200  # takes loooong
    generate_pool(eventWise_path, batch_jetInputs, [batch_size],
                  end_time=end_time)
    

# clustering --------------------------------------------------------

def batch_cluster(eventWise, jet_class,
                    jet_name, batch_size, **cluster_parameters):
    """
    A worker to cluster jets in one process.
    Not thread safe with respect to the eventWise file,
    the eventWise file should be unique to this worker,
    if multiple workers are needed the eventWise file needs to
    be split ahead of time.

    Parameters
    ----------
    eventWise_path : str
        File path the the eventWise file that data
        should be read and written to.
    run_condition: str, int or float
        If run condition is the string "continue"
        the worker will continue clustering so long
        as a file called continue is in the same directory.
        If the run condition is a float or an int
        then the cluster algorithm will continur for the
        number of seconds equal to this number.
    jet_class : str or callable
        The algorithm to do the clustering.
        If it's a string it is the algorithms name
        in the module FormJets
    jet_name : str
        prefix of the jet variables being worked on in the file
    cluster_parameters : dict
        Dictionary of parameters to be given to the
        clustering algorithm.
    batch_size : int
        Number of events to cluster in one jump,
        higher numbers speed up the process,
        but a batch is not interuptable,
        so they also reduce the precision of the stopping
        condition.
    
    """
    finished = FormJets.cluster_multiapply(eventWise, jet_class, cluster_parameters,
                                           jet_name=jet_name, batch_length=batch_size,
                                           silent=True, save_frequency=30)
    return finished


def complete_2d_list(list_of_eventWise, fixed_point, variables_scanned=None,
                     jet_name_start="Spectral"):
    """ Get a list of varaibles that haven't yet been scanned"""
    all_cols, variable_cols, score_cols, table = \
        CompareClusters.tabulate_scores(list_of_eventWise)
    if jet_name_start is not None:
        name_col = all_cols.index("jet_name")
        mask = np.fromiter((n.startswith(jet_name_start) for n in table[:, name_col]),
                           dtype=bool)
        table = table[mask]

    if variables_scanned is None:
        variables_scanned = variable_cols
    # nan values don't always equal each other
    # so making a set of items that may inlcude nan is more complicated
    param_ranges = {}
    for name in variables_scanned:
        param_ranges[name] = set()
        has_nan = False
        for val in table[:, all_cols.index(name)]:
            try:
                if np.isnan(val):
                    has_nan = True
                else:
                    param_ranges[name].add(val)
            except TypeError:
                param_ranges[name].add(val)
        if has_nan:
            param_ranges[name].add(np.nan)
    
    param_list = []
    for pair in itertools.combinations(variables_scanned, 2):
        indices = [all_cols.index(n) for n in pair]
        # get what matches the other requirments
        fixed_here = {k: v for k, v in fixed_point.items() if k not in pair}
        possible_match_mask = CompareClusters.filter_matching(all_cols, table,
                                                              approx=fixed_here)
        # work out which combinations havent been done
        for values in itertools.product(param_ranges[pair[0]],
                                        param_ranges[pair[1]]):
            for i in np.where(possible_match_mask)[0]:
                found = table[i][indices]
                if (CompareClusters.soft_equality(found[0], values[0])
                     and CompareClusters.soft_equality(found[1], values[1])):
                    # this si a match,
                    # prevent checking this row again
                    possible_match_mask[i] = False
                    break
            else:
                # we never found a match
                to_scan = dict(zip(pair, values))
                to_scan.update(fixed_here)
                param_list.append(to_scan)
    return param_list


def list_scan_parameters(scan_parameters, fix_parameters=None):
    # put the things to be iterated over into a fixed order
    key_order = list(scan_parameters.keys())
    ordered_values = [scan_parameters[key] for key in key_order]
    num_combinations = np.product([len(vals) for vals in ordered_values])
    print(f"This scan contains {num_combinations} combinations to test.")
    if fix_parameters is None:
        fix_parameters = {}
    else:
        for name in fix_parameters:
            assert name not in scan_parameters, name
    scan_list = []
    for values in itertools.product(*ordered_values):
        scan = dict(zip(key_order, values))
        scan.update(fix_parameters)
        scan_list.append(scan)
    return scan_list


def create_scan_lists(eventWise_path, jet_class,
                      scan_parameters, fix_parameters=None):
    # get a full list
    full_param_list = list_scan_parameters(scan_parameters, fix_parameters)
    param_list = []
    # go through checking which items of that list are not yet done
    # retain and name them
    if isinstance(jet_class, str):
        jet_class_name = jet_class
    else:
        jet_class_name = jet_class.__name__
    all_cols, var_cols, table = tabulate_fragments(eventWise_path)
    if len(table):
        existing_names = table[:, all_cols.index("jet_name")]
        for params in full_param_list:
            matches = CompareClusters.filter_matching(all_cols, table, params)
            if not np.any(matches):
                param_list.append(params)
        name_gen = name_generator(jet_class_name, existing_names)
    else:
        param_list = full_param_list
        name_gen = name_generator(jet_class_name, [])
    name_list = [next(name_gen) for _ in param_list]
    # the class is all the same
    num_combinations = len(param_list)
    class_list = [jet_class]*num_combinations
    return name_list, class_list, param_list


def benchmark_inputs():
    name_list = []
    param_list = []
    class_list = []
    # antikt jets
    name_list.append("AntiKTp4Jet")
    params = {"DeltaR": .4, "ExpofPTInput": -1, 
              "ExpofPTFormatInput": "genkt", "PhyDistance": "angular"}
    param_list.append(params)
    class_list.append(FormJets.GeneralisedKT)
    name_list.append("AntiKTp8Jet")
    params = {"DeltaR": .8, "ExpofPTInput": -1, 
              "ExpofPTFormatInput": "genkt", "PhyDistance": "angular"}
    param_list.append(params)
    class_list.append(FormJets.GeneralisedKT)
    # cambridge aachen jets
    name_list.append("CAp4Jet")
    params = {"DeltaR": .4, "ExpofPTInput": 0, 
              "ExpofPTFormatInput": None, "PhyDistance": "angular"}
    param_list.append(params)
    class_list.append(FormJets.GeneralisedKT)
    name_list.append("CAp8Jet")
    params = {"DeltaR": .8, "ExpofPTInput": 0, 
              "ExpofPTFormatInput": None, "PhyDistance": "angular"}
    param_list.append(params)
    class_list.append(FormJets.GeneralisedKT)
    # kt jets
    name_list.append("KTp4Jet")
    params = {"DeltaR": .4, "ExpofPTInput": 1, 
              "ExpofPTFormatInput": "genkt", "PhyDistance": "angular"}
    param_list.append(params)
    class_list.append(FormJets.GeneralisedKT)
    name_list.append("KTp8Jet")
    params = {"DeltaR": .8, "ExpofPTInput": 1, 
              "ExpofPTFormatInput": "genkt", "PhyDistance": "angular"}
    param_list.append(params)
    class_list.append(FormJets.GeneralisedKT)
    # show spectral
    #params = {'CombineSize': 'sum',
    #          'DeltaR': 1.28,
    #          'EigDistance': 'abscos',
    #          'EigNormFactor': 1.5000000000000004,
    #          'ExpofPTFormat': 'Luclus',
    #          'ExpofPTMultiplier': 0,
    #          'ExpofPTPosition': 'input',
    #          'Laplacien': 'symmetric',
    #          'NumEigenvectors': np.inf,
    #          'PhyDistance': 'angular',
    #          'Sigma': 0.2,
    #          'StoppingCondition': 'meandistance',
    #          'AffinityExp': 2.0,
    #          'AffinityType': 'exponent',
    #          'EigenvalueLimit': np.inf}
    #name_list.append("ShowSpectralJet")
    #param_list.append(param_list)
    #class_list.append(FormJets.Spectral)
    return name_list, class_list, param_list


def copy_inputs(eventWise_path_to_cluster, eventWise_path_to_copy, end_time, jet_class=None):
    eventWise_to_copy = Components.EventWise.from_file(eventWise_path_to_copy)
    unprocessed_name_list = FormJets.get_jet_names(eventWise_to_copy)
    name_keys = {name:name for name in FormJets.cluster_classes}
    if jet_class is None:
        class_list = []
        name_list = []
        while unprocessed_name_list:
            name = unprocessed_name_list.pop()
            for key in name_keys:
                if key in name:
                    class_list.append(name_keys[key])
                    break
            else:
                print(f"Can't tell what jet class {name} is")
                c_name = InputTools.list_complete("Name the jet class (blank to skip); ",
                                                  FormJets.cluster_classes).strip()
                if not c_name:
                    continue
                class_list.append(c_name)
                # assume everything up to the word "Jet" could be a key
                name_keys[name.split("Jet", 1)[0]] = c_name
            name_list.append(name)
    else:
        name_list = unprocessed_name_list
        class_list = [jet_class]*len(name_list)
    print(f"Found {len(name_list)} jets to copy")
    param_list = [FormJets.get_jet_params(eventWise_to_copy, name) for name in name_list]
    assert len(param_list) == len(name_list)
    assert len(class_list) == len(name_list)
    return name_list, class_list, param_list


def random_parameters(jet_class=None, desired_parameters=None, omit_parameters=None):
    """
    

    Parameters
    ----------
    jet_class :
        Default value = None)

    Returns
    -------

    
    """
    if jet_class is None:
        jet_classes = ['SpectralMean', 'SpectralFull', 'Splitting', 'Indicator', 'Home']
        jet_class = np.random.choice(jet_classes)
    params = {}
    permitted_vals = getattr(FormJets, jet_class).permited_values
    if desired_parameters is None:
        desired_parameters = permitted_vals.keys()
    if omit_parameters is not None:
        desired_parameters = [x for x in desired_parameters if x not in omit_parameters]
    for key, selection in permitted_vals.items():
        if key not in desired_parameters:
            continue
        if key == 'DeltaR' or key == 'MaxMeanDist':
            params[key] = np.around(np.random.uniform(0, 1.5), 1)
        elif (key == 'ExpofPTInput' or key == 'ExpofPTAffinity'
              or key == 'ExpofPTEmbedding'):
            params[key] = np.around(np.random.uniform(-1., 1.), 1)
        elif key == 'NumEigenvectors':
            params[key] = np.random.randint(2, 10)
        elif key == 'MaxCutScore':
            params[key] = np.around(np.random.uniform(0.2, 1.), 1)
        elif key == 'BaseJump':
            params[key] = np.around(np.random.uniform(0.01, 0.5), 2)
        elif key == 'JumpEigenFactor':
            params[key] = np.around(np.random.uniform(0., 100), -1)
        elif key == 'CutoffKNN':
            params[key] = np.random.choice([None, np.random.randint(2, 10)])
        elif key == 'CutoffDistance':
            params[key] = np.random.choice([None, np.around(np.random.uniform(0., 10.), 1)])
        else:  # all the remaining ones are selected from lists
            params[key] = np.random.choice(selection)
    return jet_class, params


# TODO needs updates
def monte_carlo(eventWise_path, end_time, jet_class=None, fixed_parameters=None):
    """
    

    Parameters
    ----------
    eventWise_path :
        param jet_class:  (Default value = None)
    jet_class :
        (Default value = None)
    end_time :
        

    Returns
    -------

    
    """
    if jet_class == '':
        jet_class = None
    change_class = jet_class is None
    all_cols, var_cols, table = tabulate_fragments([eventWise_path])
    existing_names = table[:, all_cols.index("jet_names")]
    name_gen = name_generator(jet_class, existing_names)
    if fixed_parameters is None:
        fixed_parameters = {}
    while time.time() < end_time:
        if change_class:
            jet_class = None
        jet_class, next_try = random_parameters(jet_class, omit_parameters=fixed_parameters)
        next_try.update(fixed_parameters)
        print(f"Next try is {jet_class}; {next_try}")
        jet_name = next(name_gen)
        generate_pool(eventWise_path, jet_class, next_try, jet_name, True, end_time=end_time)



def run_list(eventWise_path, end_time, class_list, param_list, name_list):
    start_time = time.time()
    batch_size = 200
    num_combinations = len(param_list)
    finished = 0
    for i, jet_name in enumerate(name_list):
        parameters = param_list[i]
        # getting here means it hasn't been done
        print(f"{i/num_combinations:.1%} {jet_name}", flush=True)
        cluster_args = [class_list[i], jet_name, batch_size]
        generate_pool(eventWise_path, batch_cluster, cluster_args,
                      parameters, end_time=end_time)
        finished += 1
        if time.time() > end_time:
            break
    time_elapsed = time.time() - start_time
    print(f"Done {finished} in {time_elapsed/60:.1f} minutes")
    if i >= num_combinations - 1:
        print(f"Finished {num_combinations} parameter combinations")
    else:
        per_combinations = time_elapsed/finished
        remaining = num_combinations - i - 1
        time_needed = (remaining*per_combinations)/60
        print(f"Estimate {time_needed:.1f}" +
              " additional minutes needed to complete")


# GenKT 
fix_GenKT = dict(PhyDistance='angular',
                 ExpofPTFormatInput='genkt')
scan_GenKT = dict(DeltaR=np.arange(0.2, 1.7, 0.2),
                  ExpofPTInput=np.linspace(-1, 1, 5))


# Spectral MaxMeanDist (default 500000) vs EigenvalueLimit (default 1)
scan_Spectral1 = dict(MaxMeanDist=np.linspace(1e5, 9e5, 5),
                      Sigma=np.linspace(0.5, 1.5, 3))
fix_Spectralpt = {
                  'ExpofPTInput': 0.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTFormatInput': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'genkt',
                  'PhyDistance': 'angular',
                  'EmbedDistance': 'euclidiean',
                  'EmbedHardness': None,
                  'Laplacian': 'pt',
                  'ExpofPhysDistance': 2.,
                  'EigenvalueLimit': 0.1,
                  }

scan_Spectral2a = dict(MaxMeanDist=np.linspace(1, 1.6, 7),
                      Sigma=np.linspace(0.2, 0.6, 5),
                      CutoffKNN=[2, 4, 6, None])
scan_Spectral2b = dict(MaxMeanDist=np.linspace(0.6, 1.2, 7),
                       Sigma=np.linspace(0.4, 0.8, 5),
                       CutoffKNN=[10, 20, None])
scan_Spectral2c = dict(MaxMeanDist=np.linspace(0.2, 0.8, 7),
                       Sigma=np.linspace(0.4, 0.8, 5),
                       CutoffKNN=[2, 40, None])
fix_Spectral2 = {
                  'EigenvalueLimit': 0.4,
                  'ExpofPTInput': 0.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTFormatInput': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'PhyDistance': 'angular',
                  'EmbedDistance': 'euclidiean',
                  'EmbedHardness': 'pt',
                  'Laplacian': 'symmetric',
                  'ExpofPhysDistance': 2.,
                  }

scan_Spectral3a = dict(MaxMeanDist=np.linspace(0.3, 0.4, 2),
                       Sigma=np.linspace(0.3, 0.7, 5),
                       CutoffKNN=[2, 4, 6, None])
fix_Spectral3 = {
                  'EigenvalueLimit': 0.4,
                  'ExpofPTInput': 0.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTFormatInput': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'PhyDistance': 'angular',
                  'EmbedDistance': 'euclidiean',
                  'EmbedHardness': 'pt',
                  'Laplacian': 'symmetric',
                  'ExpofPhysDistance': 2.,
                  }
scan_Spectral4a = dict(MaxMeanDist=np.linspace(0.3, 0.4, 2),
                       Sigma=np.linspace(0.3, 0.7, 5),
                       EigenvalueLimit=np.linspace(0.2, 0.6, 5),
                       CutoffKNN=[2, 4, 6, None])
fix_Spectral4 = {
                  'ExpofPTInput': 0.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTFormatInput': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'PhyDistance': 'angular',
                  'EmbedDistance': 'euclidiean',
                  'EmbedHardness': 'pt',
                  'Laplacian': 'symmetric',
                  'ExpofPhysDistance': 2.,
                  }
# autonaming jets

scan_Spectral5a = dict(EigenvalueLimit=np.linspace(0.3, 0.6, 4),
                       Sigma=np.linspace(0.4, 0.8, 5),
                       CutoffKNN=[2, 4, 6, 8, None],
                       )


fix_Spectral5b =  {
                  'MaxMeanDist': 0.3,
                  'EmbedDistance': 'euclidiean',
                  'EmbedHardness': 'pt',
                  'ExpofPTAffinity': 0.0,
                  'ExpofPTEmbedding': 2.0,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTFormatInput': None,
                  'ExpofPTInput': 0.0,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }


scan_Spectral6a = dict(
                       Sigma=np.linspace(0.4, 0.8, 5),
                       CutoffKNN=[2, 4, 8, None],
                       )

fix_Spectral6 =  {
                  'MaxMeanDist': 0.3,
                  'EigenvalueLimit': 0.4,
                  'EmbedDistance': 'euclidiean',
                  'EmbedHardness': 'pt',
                  'ExpofPTAffinity': 0.0,
                  'ExpofPTEmbedding': 2.0,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTFormatInput': None,
                  'ExpofPTInput': 0.0,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }


scan_Spectral7 = dict(
                        MaxMeanDist=np.linspace(0.5, 0.8, 4),
                        Sigma=np.linspace(0.5, 1., 6),
                        CutoffKNN=[2, 4, 6, 8],
                       )

fix_Spectral7 =  {
                  'EigenvalueLimit': 0.5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTAffinity': 0.0,
                  'ExpofPTEmbedding': 2.0,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTFormatInput': None,
                  'ExpofPTInput': 0.0,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }


scan_Spectral8 = dict(
                        MaxMeanDist=np.linspace(0.1, 0.4, 4),
                        EigenvalueLimit=np.linspace(0.4, 0.7, 4),
                        CutoffKNN=[3, 4, 5, 6, 7],
                       )

fix_Spectral8 =  {
                  'Beta': 0.,
                  'ClipBeta': 0.1,
                  'Sigma': 0.6,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTInput': 0.0,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 10,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }


scan_Spectral9 = dict(
                        Sigma=np.linspace(0.5, 1., 6),
                        ExpofPTInput=[-1, 0, 1],
                        MaxMeanDist=[0.7, 0.8],
                       )

fix_Spectral9 =  {
                  'Beta': 0.,
                  'ClipBeta': 0.1,
                  'EigenvalueLimit': 0.7,
                  'CutoffKNN': 5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTFormatInput': 'genkt',
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }


scan_Spectral10 = dict(
                        Sigma=np.linspace(0.7, 1.2, 6),
                        MaxMeanDist=[0.6, 0.7, 0.8],
                        CutoffKNN=[4, 5, 6],
                       )

fix_Spectral10 =  {
                  'Beta': 0.,
                  'ClipBeta': 0.1,
                  'EigenvalueLimit': 0.7,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }

scan_Spectral11 = dict(
                        Sigma=np.linspace(0.7, 1.2, 6),
                        CutoffKNN=[4, 5, 6],
                        EigenvalueLimit=[0.6, 0.7, 0.8],
                       )

fix_Spectral11 =  {
                'MaxMeanDist': 0.7,
                  'Beta': 0.,
                  'ClipBeta': 0.1,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }


scan_Spectral12 = dict(
                        Sigma=np.linspace(0.7, 1.2, 6),
                        Beta=np.linspace(0., 2., 5),
                        ClipBeta=[1e-5, 0.01, 0.1, 0.5]
                       )

fix_Spectral12 =  {
                  'CutoffKNN': 5.,
                  'EigenvalueLimit': 0.6,
                  'MaxMeanDist': 0.7,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }
scan_Spectral13 = dict(
                        Sigma=np.linspace(0.9, 1.2, 6),
                        CutoffKNN=[5, 6, 7],
                        EigenvalueLimit=[0.8, 0.9, 1.],
                       )

fix_Spectral13 =  {
                  'Beta': 0.5,
                  'ClipBeta': 1e-5,
                  'MaxMeanDist': 0.8,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }

scan_Spectral14 = dict(
                        Beta=np.linspace(0.1, 0.8, 8),
                        MaxMeanDist=np.linspace(0.5, 0.9, 5)
                       )

fix_Spectral14 =  {
                  'Sigma': 1.,
                  'CutoffKNN': 9,
                  'EigenvalueLimit': 1.,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }

scan_Spectral15 = dict(
                        MaxMeanDist=np.linspace(0.5, 1.2, 5),
                        CutoffKNN=[7,8,9,10],
                       )

fix_Spectral15 =  {
                  'Beta': 0,
                  'Sigma': 1.,
                  'EigenvalueLimit': 1.,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'symmetric',
                  'PhyDistance': 'angular',
                  }


scan_Spectral16a = dict(
                        MaxMeanDist=np.linspace(0.9, 1.2, 5),
                        Sigma=np.linspace(0.6, 1., 5),
                       )

fix_Spectral16a =  {
                  'CutoffKNN': 5,
                  'Beta': 0,
                  'EigenvalueLimit': 0.2,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }


scan_Spectral16b = dict(
                        MaxMeanDist=np.linspace(0.9, 1.2, 5),
                        CutoffKNN=[4, 5, 6, 7],
                        EigenvalueLimit=[0.1, 0.2, 0.3, 0.4]
                       )

fix_Spectral16b =  {
                  'Sigma': 0.9,
                  'Beta': 0,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }

scan_Spectral16c = dict(
                        MaxMeanDist=np.linspace(1., 1.6, 4),
                        CutoffKNN=[4, 5, 6, 7],
                        Sigma=[0.7, 0.8, 0.9, 1.]
                       )

fix_Spectral16c =  {
                  'Beta': 0,
                  'ClipBeta': 1e-5,
                  'EigenvalueLimit': 0.2,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTEmbedding': 2.,
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }

scan_Spectral16d = dict(
                        MaxMeanDist=np.linspace(1., 1.4, 3),
                        Beta=[0, 0.5, 1., 2.],
                        ExpofPTEmbedding=[0.5, 1., 2., 4.],
                       )

fix_Spectral16d = {
                  'CutoffKNN': 6,
                  'Sigma': 0.7,
                  'ClipBeta': 1e-5,
                  'EigenvalueLimit': 0.2,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }

scan_Spectral16e = dict(
                        MaxMeanDist=np.linspace(1.2, 1.8, 4),
                        ExpofPTEmbedding=[0.1, 0.3, 0.5, 0.7, 0.9],
                       )

fix_Spectral16e = {
                  'Beta': 0,
                  'CutoffKNN': 6,
                  'Sigma': 0.7,
                  'ClipBeta': 1e-5,
                  'EigenvalueLimit': 0.2,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }

scan_Spectral16f = dict(
                        MaxMeanDist=np.linspace(1.2, 1.6, 3),
                        ExpofPTEmbedding=[0.3, 0.5, 0.7],
                        Sigma=np.linspace(0.5, 0.9, 5)
                       )

fix_Spectral16f = {
                  'Beta': 0,
                  'CutoffKNN': 6,
                  'ClipBeta': 1e-5,
                  'EigenvalueLimit': 0.2,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }


scan_Spectral16g = dict(
                        MaxMeanDist=np.linspace(1., 1.6, 4),
                        ExpofPTEmbedding=[0.4, 0.6, 0.8, 1.],
                        EigenvalueLimit=[0.05, 0.1, 0.2, 0.3]
                       )

fix_Spectral16g = {
                  'Sigma': 0.2,
                  'Beta': 0,
                  'CutoffKNN': 6,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }


scan_Spectral16h = dict(
                        MaxMeanDist=np.linspace(1., 1.6, 4),
                        ExpofPTEmbedding=[0.6],
                        EigenvalueLimit=[0.1],
                        Sigma=[0.4, 0.5, 0.6, 0.7, 0.8],
                       )


fix_Spectral16h = {
                  'Beta': 0,
                  'CutoffKNN': 6,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }



scan_SpectralBest1 = dict(
                        MaxMeanDist=[1.2],
                        ExpofPTEmbedding=[0.6],
                        EigenvalueLimit=[0.1]
                       )

fix_SpectralBest1 = {
                  'Sigma': 0.6,
                  'Beta': 0,
                  'CutoffKNN': 6,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }



scan_SpectralBest2 = dict(
                        MaxMeanDist=[1.2],
                        ExpofPTEmbedding=[0.6],
                        EigenvalueLimit=[0.1]
                       )

fix_SpectralBest2 = {
                  'Sigma': 0.2,
                  'Beta': 0,
                  'CutoffKNN': 6,
                  'ClipBeta': 1e-5,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'suppressedkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }



scan_Spectral17 = dict(
                        MaxMeanDist=np.linspace(0.8, 1.6, 5),
                        ExpofPTEmbedding=[0.5, 1., 2., 4.],
                       )

fix_Spectral17 = {
                  'Beta': 0,
                  'CutoffKNN': 6,
                  'Sigma': 0.7,
                  'ClipBeta': 1e-5,
                  'EigenvalueLimit': 0.2,
                  'EmbedDistance': 'angular',
                  'EmbedHardness': None,
                  'ExpofPTFormatAffinity': None,
                  'ExpofPTFormatEmbedding': 'genkt',
                  'ExpofPTAffinity': 0.,
                  'ExpofPTInput': 0,
                  'ExpofPTFormatInput': None,
                  'ExpofPhysDistance': 2.0,
                  'Laplacian': 'pt',
                  'PhyDistance': 'angular',
                  }

def tabulate_fragments(eventWise_paths):
    """ Makes the assumption that jets with the same name are the same jet"""
    if isinstance(eventWise_paths, Components.EventWise):
        eventWise_paths = eventWise_paths.path_name
    if isinstance(eventWise_paths, str):
        fragments = find_fragments(eventWise_paths)
        if fragments:
            eventWise_paths = fragments
        else:
            eventWise_paths = [eventWise_paths]
    all_cols, var_cols, _, table = \
        CompareClusters.tabulate_scores(eventWise_paths, score_cols=[])
    if len(table):
        jet_names = list(table[:, all_cols.index('jet_name')])
        single_mask = [name not in jet_names[:i]
                       for i, name in enumerate(jet_names)]
        table = table[single_mask]
    return all_cols, var_cols, table


def name_generator(jet_class, existing_names):
    """
    Returns a generator object that can make jet names that are not found in the existing names.

    Parameters
    ----------
    jet_class : str
        All generated names start with the jet class
    existing_names : list of str
        A list of names that are to be avoided

    Yields
    -------
    : str
        A name for a new jet
    
    """
    used_ids = [int(''.join(filter(str.isdigit, name))) for name in existing_names
                if name.startswith(jet_class)]
    current_id = 0
    while True:
        current_id += 1
        if current_id not in used_ids:
            yield make_jet_name(jet_class, current_id)
            used_ids.append(current_id)


def make_jet_name(jet_class, jet_id):
    """
    Form a standardised jet name from the name of the
    class and the id.

    Parameters
    ----------
    jet_class : str
        name of the jet class
    jet_id : int
        id of this clustering

    Returns
    -------
    : str
        standardised name

    """
    return f"{jet_class}{int(jet_id)}Jet"


# pileup removal ----------------------------------------------------

def batch_masks(eventWise, z_cuts, batch_length, jet_names=None):
    if jet_names is None:
        # excude jets that may already have come from masks
        jet_names = [name for name in FormJets.get_jet_names(eventWise)
                     if "PS" not in name]
    num_finished = 0
    hypers = {}
    content = {}
    for jet_name in jet_names:
        for z_cut in z_cuts:
            # need this at the top of the loop
            # so that if the loop ends at the end of the batch
            # we return true
            if num_finished == batch_length:
                eventWise.append_hyperparameters(**hypers)
                eventWise.append(**content)
                return False
            mask_name = \
                RemovePileup.get_base_name(jet_name, True, z_cut) + "Mask"
            if mask_name in eventWise.columns:
                continue
            hypers1, content1 = RemovePileup.add_softdrop_mask(
                eventWise, jet_name, z_cut, beta=0, existing=True,
                append=False, silent=True)
            hypers.update(hypers1)
            content.update(content1)
            hypers2, content2 = RemovePileup.add_softdrop_mask(
                eventWise, jet_name, z_cut, beta=0, existing=False,
                append=False, silent=True)
            hypers.update(hypers2)
            content.update(content2)
            num_finished += 1
        eventWise.append_hyperparameters(**hypers)
        eventWise.append(**content)
    return True


def batch_filter(eventWise, batch_length):
    mask_names = [name for name in eventWise.columns
                  if name.endswith("Mask") and "_PS" in name
                  and "PS" not in name.split('_', 1)[0]]
        
    num_finished = 0
    content = {}
    hypers = {}
    for mask_name in mask_names:
        # need this at the top of the loop
        # so that if the loop ends at the end of the batch
        # we return true
        if num_finished == batch_length:
            eventWise.append(**content)
            eventWise.append_hyperparameters(**hypers)
            return False
        filtered_name, jet_name = RemovePileup.get_filtered_name(mask_name)
        if filtered_name + "_Label" in eventWise.columns:
            continue
        new_hypers, new_content = RemovePileup.filter_with_mask(
            eventWise, mask_name, append=False)
        hypers.update(new_hypers)
        content.update(new_content)
        num_finished += 1
    eventWise.append_hyperparameters(**hypers)
    eventWise.append(**content)
    return True


def run_modified_mass_drop(eventWise_path, end_time, z_cuts, jet_names=None):
    batch_length = 4
    generate_pool(eventWise_path, batch_masks,
                  [z_cuts, batch_length, jet_names],
                  end_time=end_time)
    if time.time() > end_time:
        return False
    batch_length = 10
    generate_pool(eventWise_path, batch_filter, [batch_length],
                  end_time=end_time)
    return True


# scoring -----------------------------------------------------------


def run_score(eventWise_path, end_time, dijet_mass):
    kwargs = dict(dijet_mass=dijet_mass, end_time=end_time,
                  overwrite=False, silent=True)
    generate_pool(eventWise_path, CompareClusters.append_scores,
                  function_args=[], function_kwargs=kwargs, end_time=end_time)


# construct masses -------------------------------------------------

def batch_correct_masses(eventWise, jet_pt_cut, batch_length, jet_names=None):
    if jet_names is None:
        jet_names = FormJets.get_jet_names(eventWise)
    hard_event_pids = [25, 35]
    sig_bg = 'both'
    suffix = f"_Correct{hard_event_pids[0]}{sig_bg}Mass"
    unfinished_jets = [name for name in jet_names
                       if name + suffix not in eventWise.columns]
    MassPeaks.correct_pairs(eventWise, unfinished_jets[:batch_length],
                            hard_event_pids, jet_pt_cut=jet_pt_cut,
                            signal_background=sig_bg, recalculate=False,
                            silent=True)
    return len(unfinished_jets) <= batch_length


def run_correct_masses(eventWise_path, end_time, jet_pt_cut):
    batch_length = 10
    args = [jet_pt_cut, batch_length]
    generate_pool(eventWise_path, batch_correct_masses,
                  function_args=args, end_time=end_time)

# control flow -----------------------------------------------------

def complete_sequence(eventWise_path, jet_class, end_time, scan_parameters,
                      fix_parameters=None, z_cuts=None, dijet_mass=None, 
                      jet_pt_cut=None, irc_prep=False,
                      add_benchmarks=True, recombine=False):
    """
    Scan over all combinations of a range of options. then score the result

    Parameters
    ----------
    eventWise_path : str
        Path to the dataset used for input and writing outputs.
    jet_class : str
    end_time : int
        time to stop scanning.
    scan_parameters : dict or str
    fix_parameters : dict
    dijet_mass : float
        mass of the dijets for scoring
        if not given the events are not scored
    irc_prep: bool
        should the file be preped for irc calculations?
    
    """
    # inputs
    run_jetInputs(eventWise_path, end_time)
    if time.time() > end_time:
        return
    # work out what to scan
    if isinstance(scan_parameters, str):
        # then the scan should be coppied from another eventWise
        eventWise_to_copy = scan_parameters
        name_list, class_list, param_list = copy_inputs(eventWise_path, eventWise_to_copy, end_time, jet_class=jet_class)
    else:
        name_list, class_list, param_list = \
            create_scan_lists(eventWise_path, jet_class, scan_parameters, fix_parameters)
    if add_benchmarks:
        b_name, b_class, b_param = benchmark_inputs()
        name_list += b_name
        class_list += b_class
        param_list += b_param
    assert len(name_list) == len(param_list)
    assert len(class_list) == len(param_list)
    # cluster jets
    run_list(eventWise_path, end_time, class_list, param_list, name_list)
    if time.time() > end_time:
        return
    # make pileup free jets
    if z_cuts is not None:
        run_modified_mass_drop(eventWise_path, end_time, z_cuts)
    if time.time() > end_time:
        return
    # score clusterings
    run_score(eventWise_path, end_time, dijet_mass)
    if time.time() > end_time:
        return
    # calculate mass peaks
    if jet_pt_cut is not None:
        run_correct_masses(eventWise_path, end_time, jet_pt_cut)
    if time.time() > end_time:
        return
    # recombine jets
    if not recombine or isinstance(eventWise_path, list):
        return
    new_path = combine_completed(eventWise_path, only_hyper=False)
    if time.time() > end_time:
        return
    # remove incomplete attempts
    remove_partial([new_path])
    if time.time() > end_time:
        return
    # do irc prep if required
    if irc_prep:
        CompareDatasets.append_all(new_path, end_time)


def combine_completed(eventWise_path, only_hyper):
    if isinstance(eventWise_path, list):
        fragment_path = os.path.split(eventWise_path[0])[0]
        fragments = eventWise_path
    else:
        fragments = find_fragments(eventWise_path)
        fragment_path = os.path.split(fragments[0])[0]
    example = Components.EventWise.from_file(fragments[0])
    hyper_columns = example.hyperparameter_columns

    if only_hyper:
        def check_wanted(name):
            if name == "Event_n":
                return True
            if "_Correct" in name and name.endswith("bothMass"):
                return True
            if name.endswith("_SeperateJets"):
                return True
            if (name.startswith("DescendantMass") or
                    name.startswith("DescendantTags")):
                return True
            return name in hyper_columns
    else:
        check_wanted = None

    def check_weighted_average(name):
        suffix = name.split('_', 1)[1]
        return suffix in CompareClusters.SCORE_COLS
    
    new_ew = Components.EventWise.combine(
        fragment_path, "", fragments,
        check_weighted_average=check_weighted_average,
        check_wanted=check_wanted)
    return new_ew.path_name


if __name__ == '__main__':
    eventWise_path = InputTools.get_file_name(
        "Where is the eventwise of collection fo eventWise? ",
        Components.EventWise.FILE_EXTENTION)
    duration = InputTools.get_time(
        "How long to make clusters for (negative for unending)? ")
    if duration < 0:
        end_time = np.Inf
    else:
        end_time = time.time() + duration
    print(f"Ending at {end_time}")
    if InputTools.yesNo_question("Monte carlo? "):
        names = FormJets.cluster_classes
        jet_class = InputTools.list_complete("Jet class? ", names).strip()
        #monte_carlo(eventWise_path, end_time, jet_class=jet_class)
        monte_carlo(eventWise_path, end_time, jet_class=jet_class, fixed_parameters=fix_hacky)

