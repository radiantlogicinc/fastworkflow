import argparse
import os
import sys
import glob
import ast

import fastworkflow
from fastworkflow.build.command_file_generator import validate_python_syntax_in_dir, validate_command_file_components_in_dir, verify_commands_against_context_model, validate_command_imports
from fastworkflow.build import ast_class_extractor
from fastworkflow.core.command_directory import declares_signature
from fastworkflow.build.command_file_generator import generate_command_files as real_generate_command_files
from fastworkflow.build.context_model_generator import (
    derive_inherits, existing_context_files, generate_context_model as real_generate_context_model)
from fastworkflow.build.context_folder_generator import ContextFolderGenerator
from fastworkflow.build.command_stub_generator import CommandStubGenerator
from fastworkflow.build.navigator_stub_generator import NavigatorStubGenerator
from fastworkflow.utils.env import add_env_file_arguments
from fastworkflow.utils.logging import logger

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate FastWorkflow command files and context model from a Python application."
    )
    parser.add_argument('--app-dir', '-s', required=True, help='Path to the source code directory of the application')
    parser.add_argument('--workflow-folderpath', '-w', required=True, help='Path to the workflow folder where commands will be generated')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite files in output directory if present')
    parser.add_argument('--stub-commands', help='Comma-separated list of command names to generate stubs for')
    parser.add_argument('--no-startup', action='store_true', help='Skip generating the startup.py file')
    add_env_file_arguments(parser)
    return parser.parse_args()



def init_env(args) -> None:
    """``fastworkflow.init`` with the workflow's env files (``utils.env.init_from_env_files``)."""
    from fastworkflow.utils.env import init_from_env_files

    init_from_env_files(args.workflow_folderpath, getattr(args, "env_file_path", None),
                        getattr(args, "passwords_file_path", None))

def validate_directories(args):
    if not os.path.isdir(args.app_dir):
        print(f"Error: Application directory '{args.app_dir}' does not exist or is not accessible.")
        sys.exit(1)
    if not os.access(args.app_dir, os.R_OK):
        print(f"Error: Application directory '{args.app_dir}' is not readable.")
        sys.exit(1)
    
    # Create workflow folder if it doesn't exist
    if not os.path.isdir(args.workflow_folderpath):
        try:
            os.makedirs(args.workflow_folderpath, exist_ok=True)
            print(f"Created workflow directory: {args.workflow_folderpath}")
        except Exception as e:
            print(f"Error: Could not create workflow directory '{args.workflow_folderpath}': {e}")
            sys.exit(1)
    
    # Ensure the _commands directory exists under the workflow folder
    commands_dir = os.path.join(args.workflow_folderpath, "_commands")
    try:
        os.makedirs(commands_dir, exist_ok=True)
        print(f"Ensured _commands directory exists: {commands_dir}")
    except Exception as e:
        print(f"Error: Could not create _commands directory '{commands_dir}': {e}")
        sys.exit(1)
    
    # Create __init__.py in _commands directory if it doesn't exist
    init_path = os.path.join(commands_dir, "__init__.py")
    if not os.path.exists(init_path):
        with open(init_path, "w") as f:
            f.write("")

def run_command_generation(args):
    # Ensure workflow_folderpath is a Python package
    init_path = os.path.join(args.workflow_folderpath, "__init__.py")
    if not os.path.exists(init_path):
        with open(init_path, "w") as f:
            f.write("")
    
    # Define the commands directory
    commands_dir = os.path.join(args.workflow_folderpath, "_commands")
    
    # Generate command files
    py_files = [f for f in glob.glob(os.path.join(args.app_dir, '**', '*.py'), recursive=True) if not f.endswith('__init__.py')]
    all_classes = {}
    all_functions = {}
    for py_file in py_files:
        classes, functions = ast_class_extractor.analyze_python_file(py_file)
        all_classes |= classes
        all_functions |= functions

    # Resolve inherited properties for all classes
    ast_class_extractor.resolve_inherited_properties(all_classes)

    # Each context's inherits, derived from the class hierarchy. No file is written for it: the _<Context>.py files
    # that exist now are hand-written and never edited; the ones created below get the derived line.
    hand_written = existing_context_files(args.workflow_folderpath)
    context_model_data = {name: {"base": bases} for name, bases in derive_inherits(all_classes).items()}

    # Generate startup command file (unless --no-startup flag is used)
    if not args.no_startup:
        if generate_startup_command(args.workflow_folderpath, args.app_dir, args.overwrite):
            logger.info("Generated startup command file")
        else:
            logger.warning("Failed to generate startup command file")

    # Generate context folders based on the model
    folder_generator = ContextFolderGenerator(commands_root=commands_dir, model=context_model_data)
    try:
        created_folders = folder_generator.generate_folders()
        logger.info(f"Created context folders: {', '.join(created_folders.keys())}")
    except Exception as e:
        logger.error(f"Error generating context folders: {e}")
        # Continue with command generation even if folder generation fails

    # Print each context's inherits line and where it belongs; write it only into the files created above
    real_generate_context_model(all_classes, args.workflow_folderpath, hand_written)

    # Always generate command stubs if stub_commands is provided
    if args.stub_commands:
        try:
            generate_command_stubs_for_contexts(args, context_model_data)
        except Exception as e:
            logger.error(f"Error generating command stubs: {e}")
            # Continue with command generation even if stub generation fails

    # Always generate navigator stubs
    try:
        navigators_dir = os.path.join(args.workflow_folderpath, "navigators")
        navigator_generator = NavigatorStubGenerator(navigators_root=navigators_dir, model=context_model_data)

        # Generate navigators for all contexts
        generated_files = navigator_generator.generate_navigator_stubs(force=args.overwrite)

        # Log results
        logger.info(f"Generated {len(generated_files)} navigator stub files")
        for context, file_path in generated_files.items():
            logger.debug(f"  - {context}: {file_path}")
    except Exception as e:
        logger.error(f"Error generating navigator stubs: {e}")
        # Continue with command generation even if navigator generation fails

    # Generate command files
    real_generate_command_files(all_classes, commands_dir, args.app_dir, overwrite=args.overwrite, functions=all_functions)
    
    return all_classes, context_model_data


def generate_command_stubs_for_contexts(args, context_model_data):
    commands_dir = os.path.join(args.workflow_folderpath, "_commands")
    stub_generator = CommandStubGenerator(commands_root=commands_dir, model=context_model_data)

    # Parse command names
    command_names = [name.strip() for name in args.stub_commands.split(',')]

    # Generate stubs for each context
    contexts = list(context_model_data)
    generated_files = {}

    for context in contexts:
        if context_files := stub_generator.generate_command_stubs_for_context(
            context, command_names, force=args.overwrite
        ):
            generated_files[context] = context_files

    # Log results
    total_files = sum(len(files) for files in generated_files.values())
    logger.info(f"Generated {total_files} command stub files across {len(generated_files)} contexts")
    for context, files in generated_files.items():
        logger.debug(f"  - {context}: {len(files)} files")

def run_validation(args, all_classes, context_model_dict):
    errors = []
    commands_dir = os.path.join(args.workflow_folderpath, '_commands')
    
    # Check if command files were generated
    if [
        f
        for f in glob.glob(
            os.path.join(commands_dir, '**', '*.py'), recursive=True
        )
        if not f.endswith('__init__.py') and not os.path.basename(f).startswith('_') and declares_signature(f)
    ]:
        if syntax_errors := validate_python_syntax_in_dir(commands_dir):
            errors.append(f"Error: {len(syntax_errors)} syntax error(s) found in generated command files.")
        if component_errors := validate_command_file_components_in_dir(
            commands_dir
        ):
            errors.append(f"Error: {len(component_errors)} component error(s) found in generated command files.")
        # Validate command imports - commented out as it can be slow and error-prone
        # imports_ok = validate_command_imports(commands_dir)
        # if not imports_ok:
        #     errors.append("Error: Some command files could not be imported.")
    else:
        errors.append(f"Error: No command files were generated in {commands_dir}. Aborting.")
    
    # The context folders against the contexts derived from the classes (build writes no context model file)
    commands_ok = verify_commands_against_context_model(context_model_dict, commands_dir, all_classes)
    if isinstance(commands_ok, list) and commands_ok:
        errors.extend(commands_ok)
    
    # Check for startup.py file (if not explicitly skipped)
    if not args.no_startup and not os.path.isfile(os.path.join(commands_dir, 'startup.py')):
        errors.append(f"Warning: startup.py file was not generated in {commands_dir}.")
    
    return errors

def run_documentation(args):
    from fastworkflow.build.documentation_generator import (
        collect_command_files_and_context_model,
        extract_command_metadata,
        generate_readme_content,
        write_readme_file,
    )
    # Use the _commands directory specifically
    commands_dir = os.path.join(args.workflow_folderpath, '_commands')
    command_files, context_model, doc_error = collect_command_files_and_context_model(commands_dir)
    
    if doc_error:
        logger.error(f"Documentation generation error: {doc_error}")
        return
    
    command_metadata = extract_command_metadata(command_files)
    readme_content = generate_readme_content(command_metadata, context_model, args.app_dir)
    
    # Write README.md directly to the _commands directory
    if write_readme_file(commands_dir, readme_content):
        logger.info(f"README.md generated in {commands_dir}")
    else:
        logger.error("Failed to write README.md.")

def generate_startup_action(workflow_folderpath: str) -> bool:
    """Write ``startup_action.json`` naming the generated ``startup`` command, unless the workflow folder has one: the
    file every entry point runs first (``fastworkflow.workflow_startup_action``). A startup command has no Signature,
    so nothing else runs it. An existing file is the author's and is never replaced. Returns False on a write error."""
    action_path = os.path.join(workflow_folderpath, "startup_action.json")
    if os.path.exists(action_path):
        logger.debug(f"Startup action file already exists at {action_path}")
        return True
    try:
        with open(action_path, "w", encoding="utf-8") as f:
            f.write('{"command_name": "startup"}\n')
        logger.info(f"Generated startup action file: {action_path}")
        return True
    except OSError as e:
        logger.error(f"Error writing startup action file: {e}")
        return False


def generate_startup_command(workflow_folderpath: str, app_dir: str, overwrite: bool = False) -> bool:
    """Generate a startup command file in the _commands directory, and the ``startup_action.json`` that runs it
    (``generate_startup_action``; an existing one is kept).
    
    Args:
        workflow_folderpath: Path to the workflow folder
        app_dir: Path to the application source directory
        overwrite: Whether to overwrite an existing startup.py
        
    Returns:
        bool: True if the files were created or already exist, False on error
    """
    # Determine file path
    startup_path = os.path.join(workflow_folderpath, "_commands", "startup.py")

    # Check if file already exists and overwrite is False
    if os.path.exists(startup_path) and not overwrite:
        logger.debug(f"Startup file already exists at {startup_path}")
        return generate_startup_action(workflow_folderpath)

    # Get the name of the application module (last part of source_dir)
    app_module = os.path.basename(os.path.normpath(app_dir))

    # Find potential manager classes that could serve as root context. The files are sorted so that the
    # same file is chosen on every run; only the path inside the application folder is read for "manager".
    manager_classes = []
    py_files = sorted(glob.glob(os.path.join(app_dir, "**", "*.py"), recursive=True))
    for py_file in py_files:
        rel_path = os.path.relpath(py_file, app_dir)
        if "manager" in rel_path.lower():
            # This is a heuristic - files with "manager" in the name are likely to contain manager classes
            module_path = os.path.splitext(rel_path)[0].replace(os.path.sep, ".")
            manager_classes.append((module_path, py_file))

    # Default manager class if none found
    manager_import = "# TODO: Replace with your application's root context class"
    manager_class = "YourRootContextClass"

    # Use the first manager file found, if any, and the first class in it whose name contains "manager".
    # A file that cannot be read or parsed, or that defines no such class, keeps the placeholder: a made-up
    # class name would be an import that fails.
    if manager_classes:
        module_path, py_file = manager_classes[0]
        try:
            with open(py_file, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=py_file)
        except (OSError, SyntaxError, UnicodeDecodeError) as e:
            logger.warning(f"Could not read {py_file} to find the root context class: {e}")
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and "manager" in node.name.lower():
                    manager_class = node.name
                    manager_import = f"from ..{app_module}.{module_path} import {manager_class}"
                    break

    # Generate startup.py content
    startup_content = f'''import fastworkflow
{manager_import}

class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: None) -> str:
        # Initialize your application's root context here
        # This is typically a manager class that provides access to all functionality
        filepath = (
            f'{{workflow.folderpath}}/'
            '{app_module}/'
            'data.json'  # Replace with your application's data file if needed
        )
        workflow.root = {manager_class}(filepath)
        
        response = {{
            "message": "Application initialized.",
            "context": type(workflow.root).__name__
        }}

        return str(response)
'''

    # Write the file
    try:
        with open(startup_path, 'w') as f:
            f.write(startup_content)
        logger.info(f"Generated startup command file: {startup_path}")
        return generate_startup_action(workflow_folderpath)
    except Exception as e:
        logger.error(f"Error writing startup command file: {e}")
        return False

def main():  # sourcery skip: extract-method
    try:
        args = parse_args()
        init_env(args)
        validate_directories(args)
        all_classes_data, ctx_model_data = run_command_generation(args)
        if errors := run_validation(args, all_classes_data, ctx_model_data):
            print('\n'.join(errors))
            sys.exit(1)
        else:
            commands_dir = os.path.join(args.workflow_folderpath, "_commands")
            print(f"Successfully generated FastWorkflow commands in {commands_dir}")
        run_documentation(args)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

# Add this function to be imported by cli.py
def build_main(args):  # sourcery skip: extract-method
    """Entry point for the CLI build command."""
    print("Building fastworkflow...\n")

    try:
        # Skip parsing args since they're provided by the CLI
        init_env(args)
        validate_directories(args)
        all_classes_data, ctx_model_data = run_command_generation(args)
        if errors := run_validation(args, all_classes_data, ctx_model_data):
            print('\n'.join(errors))
            sys.exit(1)
        else:
            commands_dir = os.path.join(args.workflow_folderpath, "_commands")
            print(f"Successfully generated FastWorkflow commands in {commands_dir}")
        run_documentation(args)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main() 