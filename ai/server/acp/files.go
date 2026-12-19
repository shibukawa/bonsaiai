package acp

import (
	"context"
	"os"

	sdk "github.com/coder/acp-go-sdk"
	"github.com/shibukawa/bonsaiai/ai/agent/coding"
)

// editorFiles are the files of a session's read, edit and write through the client (fs/
// read_text_file, fs/write_text_file), where it says it reads or writes them: a file open in the
// editor is read as it is there, unsaved changes and all, and a change goes into its buffer. A
// file the client does not read (not text, an error), and an image or a clip (coding.MediaPath),
// is read from the disk.
type editorFiles struct {
	a           *Agent
	s           *session
	read, write bool
}

func (f *editorFiles) ReadFile(ctx context.Context, path string) ([]byte, error) {
	if f.read && !coding.MediaPath(path) { // the editor reads text; an image is read from the disk
		r, err := f.a.client().ReadTextFile(ctx, sdk.ReadTextFileRequest{SessionId: sdk.SessionId(f.s.id), Path: path})
		if err == nil {
			return []byte(r.Content), nil
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		f.a.logf("acp: %s: the editor did not read %s (%v): read from the disk", f.s.id, path, err)
	}
	return os.ReadFile(path)
}

func (f *editorFiles) WriteFile(ctx context.Context, path string, data []byte, perm os.FileMode) error {
	if !f.write {
		return os.WriteFile(path, data, perm)
	}
	_, err := f.a.client().WriteTextFile(ctx, sdk.WriteTextFileRequest{SessionId: sdk.SessionId(f.s.id), Path: path, Content: string(data)})
	return err
}
